#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "expert_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <linux/io_uring.h>
#include <chrono>
#include <algorithm>

namespace orin {

// Insertion-position policy for fresh expert entries (eviction anti-thrash knob):
//   0 = MRU (front)   — classic LRU: every miss enters as most-recently-used
//   1 = MIDDLE        — SLIP-style: misses get ~half-cache probation before eviction
//   2 = LRU (tail)    — LIP-style: one-shot experts are recycled almost immediately
// Controlled by ORIN_LRU_INSERT env var; re-hits always promote to MRU.
static int g_lru_insert_mode = 0;

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}

bool IoUring::init(unsigned entries) {
    struct io_uring_params p = {};
    ring_fd = sys_io_uring_setup(entries, &p);
    if (ring_fd < 0) {
        perror("io_uring_setup");
        return false;
    }
    sring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cring_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
    sqes_sz  = p.sq_entries * sizeof(struct io_uring_sqe);

    sq_ptr = mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
    cq_ptr = mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
    sqes   = mmap(nullptr, sqes_sz,  PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
    if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED || sqes == MAP_FAILED) {
        perror("io_uring mmap");
        destroy();
        return false;
    }

    sq_tail = (uint32_t*)((uint8_t*)sq_ptr + p.sq_off.tail);
    sq_mask = (uint32_t*)((uint8_t*)sq_ptr + p.sq_off.ring_mask);
    sq_arr  = (uint32_t*)((uint8_t*)sq_ptr + p.sq_off.array);
    cq_head = (uint32_t*)((uint8_t*)cq_ptr + p.cq_off.head);
    cq_tail = (uint32_t*)((uint8_t*)cq_ptr + p.cq_off.tail);
    cq_mask = (uint32_t*)((uint8_t*)cq_ptr + p.cq_off.ring_mask);
    cqes    = (uint8_t*)cq_ptr + p.cq_off.cqes;
    return true;
}

void IoUring::destroy() {
    if (sqes   && sqes   != MAP_FAILED) munmap(sqes, sqes_sz);
    if (cq_ptr && cq_ptr != MAP_FAILED) munmap(cq_ptr, cring_sz);
    if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sring_sz);
    if (ring_fd >= 0) close(ring_fd);
    sqes = cq_ptr = sq_ptr = nullptr;
    ring_fd = -1;
}

void IoUring::prep_read(int fd, void* dst, uint32_t len, uint64_t offset, uint64_t user_data) {
    uint32_t tail = *sq_tail;
    uint32_t idx  = tail & *sq_mask;
    struct io_uring_sqe* sqe = &((struct io_uring_sqe*)sqes)[idx];
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode    = IORING_OP_READ;
    sqe->fd        = fd;
    sqe->off       = offset;
    sqe->addr      = (uint64_t)dst;
    sqe->len       = len;
    sqe->user_data = user_data;
    sq_arr[idx]    = idx;
    __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
}

int IoUring::submit(unsigned to_submit) {
    if (to_submit == 0) return 0;
    int ret = sys_io_uring_enter(ring_fd, to_submit, 0, 0);
    if (ret < 0) perror("io_uring_enter submit");
    return ret;
}

bool IoUring::try_pop(uint64_t* user_data_out, int32_t* res_out) {
    uint32_t head = *cq_head;
    uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
    if (head == tail) return false;
    struct io_uring_cqe* cqe = &((struct io_uring_cqe*)cqes)[head & *cq_mask];
    if (user_data_out) *user_data_out = cqe->user_data;
    if (res_out)       *res_out       = cqe->res;
    __atomic_store_n(cq_head, head + 1, __ATOMIC_RELEASE);
    return true;
}

uint64_t IoUring::wait_one(int32_t* res_out) {
    uint64_t ud = 0;
    if (try_pop(&ud, res_out)) return ud;
    while (true) {
        int ret = sys_io_uring_enter(ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
        if (ret < 0 && errno == EINTR) continue;
        if (try_pop(&ud, res_out)) return ud;
    }
}

// ============================================================================
// MemAvailable query from /proc/meminfo
// ============================================================================
static size_t get_mem_available_mb() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 3000;
    char line[256];
    size_t avail_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &avail_kb) == 1) break;
    }
    fclose(f);
    return avail_kb / 1024;
}

bool OrinExpertCache::init(const OrinDenseHeader& hdr, const std::string& exp_path, int max_slots_override, int reserve_mb) {
    exp_stride_ = hdr.exp_stride_bytes;
    ple_offset_ = hdr.ple_offset;
    ple_row_b_  = hdr.ple_row_bytes;
    ple_eos_    = hdr.ple_eos_token_id;
    for (int i = 0; i < 3; ++i)  ple_mult_[i] = hdr.ple_multipliers[i];
    for (int i = 0; i < 16; ++i) {
        ple_off_[i] = hdr.ple_head_offsets[i];
        ple_vsz_[i] = hdr.ple_head_vocab_sizes[i];
    }
    tok_offset_ = hdr.tok_embd_offset;
    tok_row_b_  = hdr.tok_embd_row_bytes;

    exp_fd_ = open(exp_path.c_str(), O_RDONLY | O_DIRECT);
    if (exp_fd_ < 0) {
        fprintf(stderr, "Failed to open expert pack O_DIRECT: %s (%m)\n", exp_path.c_str());
        return false;
    }
    ple_fd_ = open(hdr.ple_path, O_RDONLY | O_DIRECT);
    if (ple_fd_ < 0) {
        fprintf(stderr, "Failed to open PLE GGUF O_DIRECT: %s (%m)\n", hdr.ple_path);
        return false;
    }
    tok_fd_ = open(hdr.tok_embd_path, O_RDONLY | O_DIRECT);
    if (tok_fd_ < 0) {
        fprintf(stderr, "Failed to open tok_embd GGUF O_DIRECT: %s (%m)\n", hdr.tok_embd_path);
        return false;
    }

    if (!exp_ring_.init(64) || !spec_ring_.init(16) || !ple_ring_.init(32)) {
        return false;
    }

    // Allocate 16 dedicated QD=16 sequential batched-prefill streaming buffers
    // BEFORE computing LRU budget so MemAvailable reflects them accurately!
    {
        size_t sbytes = (size_t)PREFILL_RING_SLOTS * (size_t)exp_stride_;
        prefill_slab_.bytes = sbytes;
        prefill_slab_.slot_count = PREFILL_RING_SLOTS;
        if (posix_memalign((void**)&prefill_slab_.host, 4096, sbytes) != 0 || !prefill_slab_.host) return false;
        for (size_t off = 0; off < sbytes; off += 4096) prefill_slab_.host[off] = 0;
        if (cudaHostRegister(prefill_slab_.host, sbytes, cudaHostRegisterMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer((void**)&prefill_slab_.dev, prefill_slab_.host, 0) != cudaSuccess) return false;
    }

    // Determine cache slot budget dynamically from remaining MemAvailable
    // Allocate in 256 MiB slabs so Tegra nvmap/IOMMU pins up to ~4+ GiB cleanly!
    size_t avail_mb = get_mem_available_mb();
    size_t budget_mb = (avail_mb > (size_t)reserve_mb) ? (avail_mb - (size_t)reserve_mb) : 512;
    int target_slots = (max_slots_override > 0)
        ? max_slots_override
        : (int)((budget_mb * 1024ULL * 1024ULL) / exp_stride_);
    target_slots = std::max(32, std::min(target_slots, TOTAL_EXPERTS));

    const size_t max_slab_bytes = 256ULL * 1024 * 1024;
    slots_per_slab_ = std::max(1, (int)(max_slab_bytes / exp_stride_));
    n_slots_ = 0;
    pool_bytes_ = 0;
    slabs_.clear();

    while (n_slots_ < target_slots) {
        int take = std::min(slots_per_slab_, target_slots - n_slots_);
        size_t sbytes = (size_t)take * (size_t)exp_stride_;
        CacheSlab sl{};
        sl.bytes = sbytes;
        sl.slot_start = n_slots_;
        sl.slot_count = take;
        if (posix_memalign((void**)&sl.host, 4096, sbytes) != 0 || !sl.host) {
            fprintf(stderr, "[OrinExpertCache] posix_memalign stopped at %d slots (%.2f GiB)\n",
                    n_slots_, pool_bytes_ / (1024.0*1024.0*1024.0));
            break;
        }
        for (size_t off = 0; off < sbytes; off += 4096) sl.host[off] = 0;
        cudaError_t err = cudaHostRegister(sl.host, sbytes, cudaHostRegisterMapped);
        if (err != cudaSuccess) {
            fprintf(stderr, "[OrinExpertCache] cudaHostRegister stopped at %d slots (%.2f GiB): %s\n",
                    n_slots_, pool_bytes_ / (1024.0*1024.0*1024.0), cudaGetErrorString(err));
            free(sl.host);
            break;
        }
        err = cudaHostGetDevicePointer((void**)&sl.dev, sl.host, 0);
        if (err != cudaSuccess) {
            cudaHostUnregister(sl.host);
            free(sl.host);
            break;
        }
        slabs_.push_back(sl);
        n_slots_ += take;
        pool_bytes_ += sbytes;
    }
    if (n_slots_ < 16) {
        fprintf(stderr, "FATAL: failed to allocate expert cache slabs\n");
        return false;
    }
    printf("[OrinExpertCache] MemAvail=%zu MiB, reserve=%d MiB -> %zu slabs = %d slots (%.2f GiB, %.2f%% of 10240 experts)\n",
           avail_mb, reserve_mb, slabs_.size(), n_slots_, pool_bytes_ / (1024.0*1024.0*1024.0),
           100.0 * n_slots_ / TOTAL_EXPERTS);

    // Allocate 2 dedicated speculative prefetch staging buffers (zero LRU pollution!)
    {
        size_t sbytes = 2ULL * (size_t)exp_stride_;
        spec_slab_.bytes = sbytes;
        spec_slab_.slot_start = n_slots_;
        spec_slab_.slot_count = 2;
        if (posix_memalign((void**)&spec_slab_.host, 4096, sbytes) != 0 || !spec_slab_.host) return false;
        for (size_t off = 0; off < sbytes; off += 4096) spec_slab_.host[off] = 0;
        if (cudaHostRegister(spec_slab_.host, sbytes, cudaHostRegisterMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer((void**)&spec_slab_.dev, spec_slab_.host, 0) != cudaSuccess) return false;
    }

    // Build flat O(1) pointer table for all LRU slots + 2 speculative slots + 16 prefill ring slots
    slot_host_ptrs_.resize(n_slots_ + 2 + PREFILL_RING_SLOTS);
    slot_dev_ptrs_.resize(n_slots_ + 2 + PREFILL_RING_SLOTS);
    for (const auto& sl : slabs_) {
        for (int i = 0; i < sl.slot_count; ++i) {
            slot_host_ptrs_[sl.slot_start + i] = sl.host + (size_t)i * exp_stride_;
            slot_dev_ptrs_[sl.slot_start + i]  = sl.dev  + (size_t)i * exp_stride_;
        }
    }
    spec_slot_idx_[0] = n_slots_;
    spec_slot_idx_[1] = n_slots_ + 1;
    slot_host_ptrs_[spec_slot_idx_[0]] = spec_slab_.host;
    slot_dev_ptrs_[spec_slot_idx_[0]]  = spec_slab_.dev;
    slot_host_ptrs_[spec_slot_idx_[1]] = spec_slab_.host + exp_stride_;
    slot_dev_ptrs_[spec_slot_idx_[1]]  = spec_slab_.dev  + exp_stride_;
    prefill_slab_.slot_start = n_slots_ + 2;
    for (int i = 0; i < PREFILL_RING_SLOTS; ++i) {
        prefill_slot_idx_[i] = n_slots_ + 2 + i;
        slot_host_ptrs_[prefill_slot_idx_[i]] = prefill_slab_.host + (size_t)i * exp_stride_;
        slot_dev_ptrs_[prefill_slot_idx_[i]]  = prefill_slab_.dev  + (size_t)i * exp_stride_;
    }

    // Initialize O(1) lookup + intrusive LRU
    for (int i = 0; i < TOTAL_EXPERTS; ++i) slot_of_[i] = -1;
    key_of_.assign(n_slots_, -1);
    lru_prev_.assign(n_slots_, -1);
    lru_next_.assign(n_slots_, -1);
    pinned_.assign(n_slots_, 0);
    {
        const char* im = getenv("ORIN_LRU_INSERT");
        if (im) {
            int v = atoi(im);
            if (v >= 0 && v <= 2) g_lru_insert_mode = v;
        }
    }
    lru_head_ = -1;
    lru_tail_ = -1;
    free_next_ = 0;

    // Zero-copy PLE staging buffer (16 x 8192 = 128 KiB)
    if (posix_memalign((void**)&ple_buf_host_, 4096, 16 * 8192) != 0) return false;
    std::memset(ple_buf_host_, 0, 16 * 8192);
    if (cudaHostRegister(ple_buf_host_, 16 * 8192, cudaHostRegisterMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer((void**)&ple_buf_dev_, ple_buf_host_, 0) != cudaSuccess) return false;

    // Zero-copy token_embd staging buffer (16 KiB) + tiny RAM L1 cache
    if (posix_memalign((void**)&tok_buf_host_, 4096, 16384) != 0) return false;
    std::memset(tok_buf_host_, 0, 16384);
    if (cudaHostRegister(tok_buf_host_, 16384, cudaHostRegisterMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer((void**)&tok_buf_dev_, tok_buf_host_, 0) != cudaSuccess) return false;

    for (int i = 0; i < TOK_CACHE_SZ; ++i) tok_cache_id_[i] = -1;
    tok_cache_data_.assign((size_t)TOK_CACHE_SZ * tok_row_b_, 0);
    return true;
}

void OrinExpertCache::destroy() {
    drain_spec_prefetch();
    exp_ring_.destroy();
    spec_ring_.destroy();
    ple_ring_.destroy();
    for (auto& sl : slabs_) {
        if (sl.host) { cudaHostUnregister(sl.host); free(sl.host); }
    }
    slabs_.clear();
    if (spec_slab_.host) {
        cudaHostUnregister(spec_slab_.host);
        free(spec_slab_.host);
        spec_slab_.host = spec_slab_.dev = nullptr;
    }
    if (prefill_slab_.host) {
        cudaHostUnregister(prefill_slab_.host);
        free(prefill_slab_.host);
        prefill_slab_.host = prefill_slab_.dev = nullptr;
    }
    if (ple_buf_host_) { cudaHostUnregister(ple_buf_host_); free(ple_buf_host_); ple_buf_host_ = ple_buf_dev_ = nullptr; }
    if (tok_buf_host_) { cudaHostUnregister(tok_buf_host_); free(tok_buf_host_); tok_buf_host_ = tok_buf_dev_ = nullptr; }
    if (exp_fd_ >= 0) { close(exp_fd_); exp_fd_ = -1; }
    if (ple_fd_ >= 0) { close(ple_fd_); ple_fd_ = -1; }
    if (tok_fd_ >= 0) { close(tok_fd_); tok_fd_ = -1; }
}

void OrinExpertCache::lru_move_front(int32_t s) {
    if (s == lru_head_) return;
    int32_t p = lru_prev_[s];
    int32_t n = lru_next_[s];
    if (p >= 0) lru_next_[p] = n;
    if (n >= 0) lru_prev_[n] = p;
    if (s == lru_tail_) lru_tail_ = p;

    lru_prev_[s] = -1;
    lru_next_[s] = lru_head_;
    if (lru_head_ >= 0) lru_prev_[lru_head_] = s;
    lru_head_ = s;
    if (lru_tail_ < 0) lru_tail_ = s;
}

int32_t OrinExpertCache::alloc_victim_slot() {
    if (free_next_ < n_slots_) {
        int32_t s = free_next_++;
        lru_prev_[s] = -1;
        lru_next_[s] = lru_head_;
        if (lru_head_ >= 0) lru_prev_[lru_head_] = s;
        lru_head_ = s;
        if (lru_tail_ < 0) lru_tail_ = s;
        return s;
    }
    // Walk from LRU tail skipping any slots pinned by the current layer
    int32_t s = lru_tail_;
    while (s >= 0 && pinned_[s]) {
        s = lru_prev_[s];
    }
    if (s < 0) {
        fprintf(stderr, "FATAL: all expert cache slots pinned!\n");
        abort();
    }
    // Evict old key
    int32_t old_key = key_of_[s];
    if (old_key >= 0) slot_of_[old_key] = -1;
    key_of_[s] = -1;

    // Place the fresh entry according to the insertion policy.
    // (s was found at/near the tail; re-link it at the requested position.)
    if (g_lru_insert_mode != 0) {
        // Unlink from current position
        int32_t p = lru_prev_[s];
        int32_t n = lru_next_[s];
        if (p >= 0) lru_next_[p] = n;
        if (n >= 0) lru_prev_[n] = p;
        if (lru_tail_ == s) lru_tail_ = p;
        if (lru_head_ == s) lru_head_ = n;

        if (g_lru_insert_mode == 2) {
            // LRU-end insertion (LIP): recycled first unless re-hit soon
            lru_next_[s] = -1;
            lru_prev_[s] = lru_tail_;
            if (lru_tail_ >= 0) lru_next_[lru_tail_] = s;
            lru_tail_ = s;
            if (lru_head_ < 0) lru_head_ = s;
        } else {
            // Middle insertion (SLIP-like): walk half the list from the tail
            int32_t at = lru_tail_;
            int steps = 0, half = n_slots_ / 2;
            while (at >= 0 && steps < half) { at = lru_prev_[at]; ++steps; }
            // Insert before 'at' (i.e., just after it in MRU->LRU order)
            if (at < 0) {
                // reached the head: insert at head
                lru_prev_[s] = -1;
                lru_next_[s] = lru_head_;
                if (lru_head_ >= 0) lru_prev_[lru_head_] = s;
                lru_head_ = s;
            } else {
                int32_t after = lru_next_[at]; // 'at' is the middle node counting from tail
                lru_next_[at] = s;
                lru_prev_[s] = at;
                lru_next_[s] = after;
                if (after >= 0) lru_prev_[after] = s;
                else lru_tail_ = s;
            }
        }
    } else {
        lru_move_front(s);
    }
    return s;
}

void OrinExpertCache::drain_spec_prefetch() {
    while (spec_inflight_ > 0) {
        int32_t br = 0;
        spec_ring_.wait_one(&br);
        spec_inflight_--;
    }
    spec_count_ = 0;
    spec_keys_[0] = spec_keys_[1] = -1;
    spec_ready_[0] = spec_ready_[1] = false;
}

void OrinExpertCache::submit_spec_prefetch(int layer, const int32_t pred_ids[8], int max_k) {
    // Reap any unused speculative CQEs from the previous layer (already finished during prior MoE!)
    drain_spec_prefetch();
    if (max_k <= 0) return;
    if (max_k > 2) max_k = 2;

    int ns = 0;
    for (int k = 0; k < 8 && ns < max_k; ++k) {
        int key = (layer << 8) | (pred_ids[k] & 0xFF);
        if (slot_of_[key] >= 0) continue; // already in GPU LRU cache!
        if (ns == 1 && spec_keys_[0] == key) continue;
        spec_keys_[ns]  = key;
        spec_ready_[ns] = false;
        uint64_t file_off = (uint64_t)key * (uint64_t)exp_stride_;
        spec_ring_.prep_read(exp_fd_, slot_host_ptrs_[spec_slot_idx_[ns]], exp_stride_, file_off, (uint64_t)ns);
        ns++;
    }
    if (ns > 0) {
        spec_count_    = ns;
        spec_inflight_ = ns;
        spec_ring_.submit((unsigned)ns);
        stats_.spec_submitted += (uint64_t)ns;
    }
}

void OrinExpertCache::resolve_and_submit_layer(
    int                 layer,
    const int32_t       ids[8],
    const float         weights[8],
    LayerResolveResult& out)
{
    out.hit_batch.count = 0;
    out.n_misses = 0;
    out.n_spec_wait = 0;
    out.n_pinned = 0;
    stats_.total_layers++;
    stats_.total_lookups += 8;

    // Non-blockingly reap any speculative prefetches that ALREADY finished during Attention/GDN!
    while (spec_inflight_ > 0) {
        uint64_t ud = 0;
        int32_t br = 0;
        if (!spec_ring_.try_pop(&ud, &br)) break;
        if (ud < 2 && br == (int32_t)exp_stride_) spec_ready_[ud] = true;
        spec_inflight_--;
    }

    // Pass 1: Collect & pin all normal LRU cache hits FIRST so none can be evicted!
    int miss_idx_list[8];
    int n_raw_miss = 0;
    for (int k = 0; k < 8; ++k) {
        int key = (layer << 8) | (ids[k] & 0xFF);
        int16_t s = slot_of_[key];
        if (s >= 0) {
            pinned_[s] = 1;
            out.pinned_slots[out.n_pinned++] = s;
            lru_move_front(s);
            int c = out.hit_batch.count++;
            out.hit_batch.expert_ptrs[c] = slot_dev_ptr(s);
            out.hit_batch.weights[c]     = weights[k];
            stats_.total_hits++;
        } else {
            miss_idx_list[n_raw_miss++] = k;
        }
    }

    if (n_raw_miss == 0) {
        stats_.zero_miss_layers++;
        return;
    }

    // Pass 2: Match raw misses against in-flight/ready speculative prefetches, else submit to exp_ring_!
    int n_m = 0;
    for (int idx = 0; idx < n_raw_miss; ++idx) {
        int k   = miss_idx_list[idx];
        int key = (layer << 8) | (ids[k] & 0xFF);

        // Check speculative prefetch table
        int matched_si = -1;
        for (int si = 0; si < spec_count_; ++si) {
            if (spec_keys_[si] == key) { matched_si = si; break; }
        }

        if (matched_si >= 0) {
            stats_.spec_hits++;
            if (spec_ready_[matched_si]) {
                // INSTANT ZERO-WAIT PROMOTION via O(1) zero-copy pointer swap!
                stats_.spec_instant++;
                int32_t v = alloc_victim_slot();
                int sp = spec_slot_idx_[matched_si];
                std::swap(slot_host_ptrs_[v], slot_host_ptrs_[sp]);
                std::swap(slot_dev_ptrs_[v],  slot_dev_ptrs_[sp]);
                pinned_[v] = 1;
                out.pinned_slots[out.n_pinned++] = v;
                key_of_[v] = key;
                slot_of_[key] = (int16_t)v;
                spec_keys_[matched_si] = -1;
                spec_ready_[matched_si] = false;

                int c = out.hit_batch.count++;
                out.hit_batch.expert_ptrs[c] = slot_dev_ptr(v);
                out.hit_batch.weights[c]     = weights[k];
                stats_.total_hits++;
            } else {
                // Still in flight on spec_ring_ (almost done!)
                int sw = out.n_spec_wait++;
                out.spec_wait_si[sw]      = matched_si;
                out.spec_wait_keys[sw]    = key;
                out.spec_wait_weights[sw] = weights[k];
                out.spec_wait_done[sw]    = false;
                stats_.total_misses++;
            }
            continue;
        }

        // Normal cache miss -> allocate LRU victim slot & submit O_DIRECT straight into it
        int32_t s = alloc_victim_slot();
        pinned_[s] = 1;
        out.pinned_slots[out.n_pinned++] = s;
        key_of_[s]    = key;
        slot_of_[key] = (int16_t)s;

        out.miss_slots[n_m]   = s;
        out.miss_keys[n_m]    = key;
        out.miss_weights[n_m] = weights[k];

        uint64_t file_off = (uint64_t)key * (uint64_t)exp_stride_;
        exp_ring_.prep_read(exp_fd_, slot_host_ptr(s), exp_stride_, file_off, (uint64_t)n_m);
        stats_.total_misses++;
        n_m++;
    }
    out.n_misses = n_m;
    if (n_m > 0) {
        exp_ring_.submit((unsigned)n_m);
    } else if (out.n_spec_wait == 0) {
        stats_.zero_miss_layers++;
    }
}

bool OrinExpertCache::wait_next_spec_hit(LayerResolveResult& res, ExpertBatchDesc& single_out) {
    // Check if any matched spec_wait already completed while we were waiting earlier
    auto try_promote = [&](int sw) -> bool {
        int si = res.spec_wait_si[sw];
        if (!spec_ready_[si]) return false;
        int key = res.spec_wait_keys[sw];
        int32_t v = alloc_victim_slot();
        int sp = spec_slot_idx_[si];
        std::swap(slot_host_ptrs_[v], slot_host_ptrs_[sp]);
        std::swap(slot_dev_ptrs_[v],  slot_dev_ptrs_[sp]);
        pinned_[v] = 1;
        res.pinned_slots[res.n_pinned++] = v;
        key_of_[v] = key;
        slot_of_[key] = (int16_t)v;
        spec_keys_[si] = -1;
        spec_ready_[si] = false;
        res.spec_wait_done[sw] = true;

        single_out.count          = 1;
        single_out.expert_ptrs[0] = slot_dev_ptr(v);
        single_out.weights[0]     = res.spec_wait_weights[sw];
        return true;
    };

    for (int sw = 0; sw < res.n_spec_wait; ++sw) {
        if (!res.spec_wait_done[sw] && try_promote(sw)) return true;
    }

    auto t0 = std::chrono::steady_clock::now();
    while (spec_inflight_ > 0) {
        int32_t br = 0;
        uint64_t ud = spec_ring_.wait_one(&br);
        spec_inflight_--;
        if (br != (int32_t)exp_stride_) {
            fprintf(stderr, "FATAL: spec io_uring read short: got %d expected %u\n", br, exp_stride_);
            return false;
        }
        if (ud < 2) spec_ready_[ud] = true;
        for (int sw = 0; sw < res.n_spec_wait; ++sw) {
            if (!res.spec_wait_done[sw] && res.spec_wait_si[sw] == (int)ud) {
                auto t1 = std::chrono::steady_clock::now();
                stats_.io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                return try_promote(sw);
            }
        }
    }
    return false;
}

bool OrinExpertCache::wait_next_miss(const LayerResolveResult& res, ExpertBatchDesc& single_out) {
    auto t0 = std::chrono::steady_clock::now();
    int32_t bytes_read = 0;
    uint64_t m = exp_ring_.wait_one(&bytes_read);
    auto t1 = std::chrono::steady_clock::now();
    stats_.io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (bytes_read != (int32_t)exp_stride_) {
        fprintf(stderr, "FATAL: expert io_uring read short: got %d expected %u (m=%llu)\n",
                bytes_read, exp_stride_, (unsigned long long)m);
        return false;
    }
    int s = res.miss_slots[m];
    single_out.count          = 1;
    single_out.expert_ptrs[0] = slot_dev_ptr(s);
    single_out.weights[0]     = res.miss_weights[m];
    return true;
}

void OrinExpertCache::finish_layer(const LayerResolveResult& res) {
    for (int i = 0; i < res.n_pinned; ++i) {
        pinned_[res.pinned_slots[i]] = 0;
    }
}

void OrinExpertCache::submit_ple_prefetch(int32_t cur_tok, int32_t prev1_tok, int32_t prev2_tok) {
    // Exact Qwen4 PLE n-gram hash matching src/models/qwen4exp.cpp:1344-1370
    int64_t ctx[3];
    ctx[0] = cur_tok;
    bool cut = false;
    int32_t prevs[2] = { prev1_tok, prev2_tok };
    for (int s = 1; s < 3; ++s) {
        int32_t t = cut ? -1 : prevs[s - 1];
        cut = cut || (t < 0) || ((uint32_t)t == ple_eos_);
        ctx[s] = cut ? (int64_t)ple_eos_ : (int64_t)t;
    }

    int32_t row_idx[16];
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * ple_mult_[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= (uint64_t)ctx[j] * ple_mult_[j];
        }
        int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            int h = base + g;
            row_idx[h] = (int32_t)(mixed % ple_vsz_[h] + ple_off_[h]);
        }
    }

    for (int h = 0; h < 16; ++h) {
        uint64_t abs_off     = ple_offset_ + (uint64_t)row_idx[h] * (uint64_t)ple_row_b_;
        uint64_t aligned_off = abs_off & ~4095ULL;
        uint32_t in_page     = (uint32_t)(abs_off - aligned_off);
        uint32_t read_len    = (in_page + ple_row_b_ <= 4096) ? 4096 : 8192;
        ple_row_offs_[h]     = (uint32_t)(h * 8192) + in_page;
        ple_ring_.prep_read(ple_fd_, ple_buf_host_ + h * 8192, read_len, aligned_off, (uint64_t)h);
    }
    ple_inflight_ = 16;
    ple_ring_.submit(16);
}

void OrinExpertCache::wait_ple_prefetch(const uint8_t*& staging_dev_out, uint32_t row_offsets_out[16]) {
    auto t0 = std::chrono::steady_clock::now();
    while (ple_inflight_ > 0) {
        int32_t res = 0;
        ple_ring_.wait_one(&res);
        if (res < 4096) {
            fprintf(stderr, "PLE io_uring short read: %d\n", res);
        }
        ple_inflight_--;
    }
    auto t1 = std::chrono::steady_clock::now();
    stats_.ple_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    staging_dev_out = ple_buf_dev_;
    for (int h = 0; h < 16; ++h) row_offsets_out[h] = ple_row_offs_[h];
}

const void* OrinExpertCache::fetch_token_embd_row(int32_t token_id) {
    // Check tiny direct-mapped L1 token cache first
    int slot = ((uint32_t)token_id) & (TOK_CACHE_SZ - 1);
    if (tok_cache_id_[slot] == token_id) {
        std::memcpy(tok_buf_host_, &tok_cache_data_[(size_t)slot * tok_row_b_], tok_row_b_);
        return tok_buf_dev_;
    }
    uint64_t abs_off     = tok_offset_ + (uint64_t)token_id * (uint64_t)tok_row_b_;
    uint64_t aligned_off = abs_off & ~4095ULL;
    uint32_t in_page     = (uint32_t)(abs_off - aligned_off);
    uint32_t read_len    = (uint32_t)((in_page + tok_row_b_ + 4095) & ~4095u);
    ssize_t r = pread(tok_fd_, tok_buf_host_, read_len, (off_t)aligned_off);
    if (r < (ssize_t)(in_page + tok_row_b_)) {
        fprintf(stderr, "token_embd O_DIRECT read failed for tok %d (r=%zd)\n", token_id, r);
        return tok_buf_dev_;
    }
    tok_cache_id_[slot] = token_id;
    std::memcpy(&tok_cache_data_[(size_t)slot * tok_row_b_], tok_buf_host_ + in_page, tok_row_b_);
    return tok_buf_dev_ + in_page;
}

void OrinExpertCache::fetch_token_embd_raw(int32_t token_id, uint8_t* dst_host) {
    int slot = ((uint32_t)token_id) & (TOK_CACHE_SZ - 1);
    if (tok_cache_id_[slot] == token_id) {
        std::memcpy(dst_host, &tok_cache_data_[(size_t)slot * tok_row_b_], tok_row_b_);
        return;
    }
    uint64_t abs_off     = tok_offset_ + (uint64_t)token_id * (uint64_t)tok_row_b_;
    uint64_t aligned_off = abs_off & ~4095ULL;
    uint32_t in_page     = (uint32_t)(abs_off - aligned_off);
    uint32_t read_len    = (uint32_t)((in_page + tok_row_b_ + 4095) & ~4095u);
    ssize_t r = pread(tok_fd_, tok_buf_host_, read_len, (off_t)aligned_off);
    if (r < (ssize_t)(in_page + tok_row_b_)) {
        fprintf(stderr, "token_embd O_DIRECT raw read failed for tok %d (r=%zd)\n", token_id, r);
        std::memset(dst_host, 0, tok_row_b_);
        return;
    }
    tok_cache_id_[slot] = token_id;
    std::memcpy(&tok_cache_data_[(size_t)slot * tok_row_b_], tok_buf_host_ + in_page, tok_row_b_);
    std::memcpy(dst_host, tok_buf_host_ + in_page, tok_row_b_);
}

const void* OrinExpertCache::lookup_and_pin_expert(int layer, int exp_id, int& slot_out) {
    int key = (layer << 8) | (exp_id & 0xFF);
    int16_t s = slot_of_[key];
    stats_.total_lookups++;
    if (s >= 0) {
        pinned_[s] = 1;
        lru_move_front(s);
        stats_.total_hits++;
        slot_out = (int)s;
        return slot_dev_ptr(s);
    }
    stats_.total_misses++;
    slot_out = -1;
    return nullptr;
}

void OrinExpertCache::unpin_slots(const int* slots, int n) {
    for (int i = 0; i < n; ++i) {
        if (slots[i] >= 0 && slots[i] < n_slots_) {
            pinned_[slots[i]] = 0;
        }
    }
}

void OrinExpertCache::prep_prefill_read(int ring_idx, int layer, int exp_id) {
    int key = (layer << 8) | (exp_id & 0xFF);
    uint64_t file_off = (uint64_t)key * (uint64_t)exp_stride_;
    exp_ring_.prep_read(exp_fd_, slot_host_ptrs_[prefill_slot_idx_[ring_idx]], exp_stride_, file_off, (uint64_t)ring_idx);
}

void OrinExpertCache::submit_prefill_reads(unsigned count) {
    if (count > 0) exp_ring_.submit(count);
}

int OrinExpertCache::wait_prefill_read() {
    auto t0 = std::chrono::steady_clock::now();
    int32_t bytes_read = 0;
    uint64_t ud = exp_ring_.wait_one(&bytes_read);
    auto t1 = std::chrono::steady_clock::now();
    stats_.io_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (bytes_read != (int32_t)exp_stride_) {
        fprintf(stderr, "FATAL: prefill io_uring read short: got %d expected %u (ring=%llu)\n",
                bytes_read, exp_stride_, (unsigned long long)ud);
        return -1;
    }
    return (int)ud;
}

int OrinExpertCache::try_promote_prefill_slot(int ring_idx, int layer, int exp_id) {
    int key = (layer << 8) | (exp_id & 0xFF);
    if (slot_of_[key] >= 0) return -1;
    // Check if an unpinned victim exists before calling alloc_victim_slot
    if (free_next_ >= n_slots_) {
        int32_t s = lru_tail_;
        while (s >= 0 && pinned_[s]) s = lru_prev_[s];
        if (s < 0) return -1;
    }
    int32_t v = alloc_victim_slot();
    int pr = prefill_slot_idx_[ring_idx];
    std::swap(slot_host_ptrs_[v], slot_host_ptrs_[pr]);
    std::swap(slot_dev_ptrs_[v],  slot_dev_ptrs_[pr]);
    pinned_[v] = 1;
    key_of_[v] = key;
    slot_of_[key] = (int16_t)v;
    return v;
}

} // namespace orin
