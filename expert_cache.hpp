#pragma once

#include "orin_types.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <string>

namespace orin {

// ============================================================================
// Raw Linux io_uring O_DIRECT Wrapper (Zero External liburing Dependency)
// ============================================================================
struct IoUring {
    int   ring_fd = -1;
    void* sq_ptr  = nullptr;
    void* cq_ptr  = nullptr;
    void* sqes    = nullptr;
    size_t sring_sz = 0;
    size_t cring_sz = 0;
    size_t sqes_sz  = 0;

    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_arr  = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    void*     cqes    = nullptr;

    bool init(unsigned entries = 64);
    void destroy();
    void prep_read(int fd, void* dst, uint32_t len, uint64_t offset, uint64_t user_data);
    int  submit(unsigned to_submit);
    // Waits for at least 1 completion and returns its user_data (and bytes read in *res_out)
    uint64_t wait_one(int32_t* res_out = nullptr);
    // Non-blocking poll for completion; returns true if one was reaped
    bool try_pop(uint64_t* user_data_out, int32_t* res_out = nullptr);
};

// ============================================================================
// Zero-Copy Unified-Memory Global LRU GPU Expert Cache + Direct-Into-Slot NVMe
// ============================================================================
struct CacheStats {
    uint64_t total_lookups = 0;
    uint64_t total_hits    = 0;
    uint64_t total_misses  = 0;
    uint64_t zero_miss_layers = 0;
    uint64_t total_layers  = 0;
    uint64_t spec_submitted = 0;
    uint64_t spec_hits      = 0;
    uint64_t spec_instant   = 0;
    double   io_wait_ms    = 0.0;
    double   ple_wait_ms   = 0.0;
};

struct LayerResolveResult {
    ExpertBatchDesc hit_batch;           // ready immediately in zero-copy GPU RAM!
    int             n_misses = 0;        // number of in-flight exp_ring_ DMAs
    int             miss_slots[8] = {};  // victim slot index for each miss (user_data = idx 0..n_misses-1)
    int             miss_keys[8]  = {};  // (layer << 8) | expert
    float           miss_weights[8] = {};
    // Matched speculative prefetches still in flight on spec_ring_
    int             n_spec_wait = 0;
    int             spec_wait_si[2] = {};
    int             spec_wait_keys[2] = {};
    float           spec_wait_weights[2] = {};
    bool            spec_wait_done[2] = {};
    // All LRU slots pinned for this layer (unpinned in finish_layer)
    int             n_pinned = 0;
    int             pinned_slots[16] = {};
};

class OrinExpertCache {
public:
    bool init(const OrinDenseHeader& hdr, const std::string& exp_path, int max_slots_override, int reserve_mb);
    void destroy();

    // Pre-Attention zero-pollution speculative prefetch: fires up to max_k (1..2) uncached
    // predicted experts onto spec_ring_ into dedicated staging buffers (zero LRU eviction!).
    void submit_spec_prefetch(int layer, const int32_t pred_ids[8], int max_k);
    void drain_spec_prefetch();

    // Resolve 8 experts for a layer:
    //  - Cache hits (plus already-finished speculative hits!) are collected into out.hit_batch
    //  - Cache misses evict unpinned LRU victims and IMMEDIATELY submit non-blocking
    //    io_uring O_DIRECT reads STRAIGHT INTO those cache victim slots!
    void resolve_and_submit_layer(
        int                  layer,
        const int32_t        ids[8],
        const float          weights[8],
        LayerResolveResult&  out);

    // Wait for ONE in-flight speculative hit, promote via O(1) pointer swap, return 1-expert desc
    bool wait_next_spec_hit(LayerResolveResult& res, ExpertBatchDesc& single_out);

    // Wait for ONE completed miss from io_uring and return a 1-expert ExpertBatchDesc
    // pointing directly at its zero-copy GPU cache slot!
    bool wait_next_miss(const LayerResolveResult& res, ExpertBatchDesc& single_out);

    // Unpin all slots for this layer after layer completes
    void finish_layer(const LayerResolveResult& res);

    // Async PLE 16-row O_DIRECT prefetch (call BEFORE Layer 0, reap BEFORE Layer 1!)
    void submit_ple_prefetch(int32_t cur_tok, int32_t prev1_tok, int32_t prev2_tok);
    void wait_ple_prefetch(const uint8_t*& staging_dev_out, uint32_t row_offsets_out[16]);

    // O_DIRECT single-row token_embd lookup into zero-copy GPU staging buffer
    const void* fetch_token_embd_row(int32_t token_id);
    // Copy raw quantized token_embd row into caller-supplied host buffer (race-free for batch gather!)
    void fetch_token_embd_raw(int32_t token_id, uint8_t* dst_host);

    // ========================================================================
    // Batched Prefill Expert Cache + 16-Slot Sequential QD=16 Streaming Ring
    // ========================================================================
    static constexpr int PREFILL_RING_SLOTS = 16;

    // Look up expert in GPU LRU cache; if hit, pins slot + moves MRU and returns dev ptr.
    // Otherwise returns nullptr and sets slot_out = -1.
    const void* lookup_and_pin_expert(int layer, int exp_id, int& slot_out);
    void        unpin_slots(const int* slots, int n);

    // Queue an O_DIRECT read for (layer, exp_id) into prefill streaming ring slot `ring_idx` (0..15)
    void        prep_prefill_read(int ring_idx, int layer, int exp_id);
    void        submit_prefill_reads(unsigned count);
    // Reap 1 completed prefill read from exp_ring_; returns ring_idx (or -1 on error)
    int         wait_prefill_read();
    const void* prefill_ring_dev_ptr(int ring_idx) const {
        return slot_dev_ptrs_[prefill_slot_idx_[ring_idx]];
    }
    // O(1) zero-copy pointer swap promoting prefill ring slot into an unpinned LRU victim slot.
    // Pins the promoted LRU slot and returns its slot index (or -1 if all slots are pinned).
    int         try_promote_prefill_slot(int ring_idx, int layer, int exp_id);

    // Optional warmup: sequentially load first/listed experts into cache
    void reset_stats() { stats_ = {}; }
    const CacheStats& stats() const { return stats_; }
    int num_slots() const { return n_slots_; }
    size_t pool_bytes() const { return pool_bytes_; }

private:
    static constexpr int TOTAL_EXPERTS = Q4_N_LAYERS * Q4_N_EXPERT; // 10240

    int      exp_fd_      = -1;
    int      ple_fd_      = -1;
    int      tok_fd_      = -1;
    uint32_t exp_stride_  = 0;
    uint64_t ple_offset_  = 0;
    uint32_t ple_row_b_   = 0;
    uint32_t ple_eos_     = 248044;
    uint64_t ple_mult_[3] = {};
    uint32_t ple_off_[16] = {};
    uint32_t ple_vsz_[16] = {};

    uint64_t tok_offset_  = 0;
    uint32_t tok_row_b_   = 0;

    // Zero-copy pinned GPU-mapped expert cache pool in 256 MiB slabs (bypasses Tegra single-call pin cap!)
    struct CacheSlab {
        uint8_t* host = nullptr;
        uint8_t* dev  = nullptr;
        size_t   bytes = 0;
        int      slot_start = 0;
        int      slot_count = 0;
    };
    std::vector<CacheSlab> slabs_;
    CacheSlab spec_slab_{};    // 2 dedicated zero-pollution speculative prefetch slots
    CacheSlab prefill_slab_{}; // 16 dedicated QD=16 sequential batched-prefill streaming slots
    std::vector<uint8_t*> slot_host_ptrs_; // size = n_slots_ + 2 + PREFILL_RING_SLOTS (O(1) zero-copy swap!)
    std::vector<uint8_t*> slot_dev_ptrs_;
    int      spec_slot_idx_[2] = {-1, -1};
    int      prefill_slot_idx_[PREFILL_RING_SLOTS] = {};
    int      slots_per_slab_ = 0;
    int      n_slots_        = 0;
    size_t   pool_bytes_     = 0;

    inline uint8_t* slot_host_ptr(int s) const { return slot_host_ptrs_[s]; }
    inline uint8_t* slot_dev_ptr(int s) const  { return slot_dev_ptrs_[s]; }

    // O(1) direct-mapped lookup + intrusive doubly-linked LRU
    int16_t              slot_of_[TOTAL_EXPERTS]; // -1 if absent
    std::vector<int32_t> key_of_;                 // -1 if empty
    std::vector<int32_t> lru_prev_;
    std::vector<int32_t> lru_next_;
    std::vector<uint8_t> pinned_;
    int32_t              lru_head_ = -1;          // MRU
    int32_t              lru_tail_ = -1;          // LRU victim
    int32_t              free_next_ = 0;

    void lru_move_front(int32_t s);
    int32_t alloc_victim_slot();

    // io_uring rings (separate ring for experts, speculative prefetch, and PLE so CQEs never mix!)
    IoUring exp_ring_;
    IoUring spec_ring_;
    IoUring ple_ring_;

    // Speculative prefetch state (at most 2 in-flight per layer)
    int32_t spec_keys_[2]  = {-1, -1};
    bool    spec_ready_[2] = {false, false};
    int     spec_count_    = 0;
    int     spec_inflight_ = 0;

    // Zero-copy staging for PLE (16 slots x 8192 B = 128 KiB) & token_embd (8192 B)
    uint8_t* ple_buf_host_ = nullptr;
    uint8_t* ple_buf_dev_  = nullptr;
    uint32_t ple_row_offs_[16] = {};
    int      ple_inflight_ = 0;

    uint8_t* tok_buf_host_ = nullptr;
    uint8_t* tok_buf_dev_  = nullptr;

    // Tiny L1 RAM cache for hot token_embd rows (512 entries x ~1.1 KB = 576 KB)
    static constexpr int TOK_CACHE_SZ = 512;
    int32_t  tok_cache_id_[TOK_CACHE_SZ];
    std::vector<uint8_t> tok_cache_data_;

    CacheStats stats_{};
};

} // namespace orin
