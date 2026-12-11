import struct, math, sys

HDR = 44952
WREF = 32
LH = 1088            # LayerWeightsHeader size (34 refs x 32)
OFF_OUTF = 1368      # output_weight WeightRef
OFF_LAYERS = 1400
OFF_VOCAB = 44920
OFF_DENSE_OFF = 1256
OFF_DENSE_BYTES = 1264
OFF_EXP = 1240       # exp_qtype..exp_stride_bytes (16 bytes)
OFF_HEAD0 = 1272     # hc_head_norm, hc_head_down, hc_head_up

LAYER_FIELDS = [
    "hc_attn_norm","hc_attn_down_inject","hc_attn_up","hc_ffn_norm","hc_ffn_down_inject","hc_ffn_up",
    "wqkv_z","ssm_beta_alpha","ssm_conv1d","ssm_dt","ssm_a","ssm_norm","ssm_out",
    "wq","wk","wv","wo","attn_q_norm","attn_k_norm","idx_q_proj","idx_k_proj","idx_q_norm","idx_k_norm",
    "ple_key","ple_value","ple_norm_key","ple_norm_query","ple_norm_conv","ple_conv1d",
    "ffn_gate_inp","ffn_gate_inp_shexp","ffn_gate_shexp","ffn_up_shexp","ffn_down_shexp",
]

def u32(b, o): return struct.unpack_from('<I', b, o)[0]
def u64(b, o): return struct.unpack_from('<Q', b, o)[0]
def f16(b, o):
    h = struct.unpack_from('<e', b, o)[0]
    return h

def ref(b, o):
    return dict(off=u64(b,o), nbytes=u64(b,o+8), qtype=u32(b,o+16), rows=u32(b,o+20), cols=u32(b,o+24))

def deq_q6k(blk):
    y = [0.0]*256
    d = f16(blk, 208)
    ql = blk[0:128]; qh = blk[128:192]
    for n in (0, 128):
        sc_off = 192 + (n // 128) * 8
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[n//2 + l] & 0xF) | ((qh[n//4 + l] & 3) << 4)) - 32
            q2 = ((ql[n//2 + l + 32] & 0xF) | (((qh[n//4 + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[n//2 + l] >> 4) | (((qh[n//4 + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[n//2 + l + 32] >> 4) | (((qh[n//4 + l] >> 6) & 3) << 4)) - 32
            y[n+l]    = d * struct.unpack_from('<b', blk, sc_off + is_+0)[0] * q1
            y[n+l+32] = d * struct.unpack_from('<b', blk, sc_off + is_+2)[0] * q2
            y[n+l+64] = d * struct.unpack_from('<b', blk, sc_off + is_+4)[0] * q3
            y[n+l+96] = d * struct.unpack_from('<b', blk, sc_off + is_+6)[0] * q4
    return y

def gsm(j, q):
    if j < 4: return q[j] & 63, q[j+4] & 63
    return (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4), (q[j+4] >> 4) | ((q[j] >> 6) << 4)

def deq_q4k(blk):
    y = [0.0]*256
    d = f16(blk, 0); mn = f16(blk, 2)
    q = blk[16:144]; is_ = 0
    for j in range(0, 256, 64):
        sc, m = gsm(is_, blk[4:16])
        d1, m1 = d*sc, mn*m
        sc, m = gsm(is_+1, blk[4:16])
        d2, m2 = d*sc, mn*m
        for l in range(32):
            y[j+l] = d1 * (q[l] & 0xF) - m1
            y[j+l+32] = d2 * (q[l] >> 4) - m2
        q = q[32:]; is_ += 2
    return y

old_p, new_p = sys.argv[1], sys.argv[2]
fo = open(old_p, 'rb'); fn = open(new_p, 'rb')
ho = fo.read(HDR); hn = fn.read(HDR)

do_o, do_n = u64(ho, OFF_DENSE_OFF), u64(hn, OFF_DENSE_OFF)
db_o, db_n = u64(ho, OFF_DENSE_BYTES), u64(hn, OFF_DENSE_BYTES)
vo_o, vo_n = u64(ho, OFF_VOCAB), u64(hn, OFF_VOCAB)
delta = db_o - db_n

print(f"arena0 old={do_o} new={do_n} (must be equal: {do_o==do_n})")
print(f"dense_bytes old={db_o} new={db_n} delta={delta}")
print(f"vocab_offset old={vo_o} new={vo_n} delta={vo_o-vo_n} (consistent: {vo_o-vo_n==delta})")
print("exp_meta identical:", ho[OFF_EXP:OFF_EXP+16] == hn[OFF_EXP:OFF_EXP+16])
print("head hc refs identical:", ho[OFF_HEAD0:OFF_OUTF] == hn[OFF_HEAD0:OFF_OUTF])

ow_o, ow_n = ref(ho, OFF_OUTF), ref(hn, OFF_OUTF)
print(f"output_weight old: off={ow_o['off']} nbytes={ow_o['nbytes']} qtype={ow_o['qtype']} rows={ow_o['rows']} cols={ow_o['cols']}")
print(f"output_weight new: off={ow_n['off']} nbytes={ow_n['nbytes']} qtype={ow_n['qtype']} rows={ow_n['rows']} cols={ow_n['cols']}")
assert ow_o['off'] == ow_n['off'] and ow_o['rows'] == ow_n['rows'] and ow_o['cols'] == ow_n['cols']
assert ow_n['qtype'] == 12 and ow_n['nbytes'] == ow_n['rows'] * 144 * (ow_n['cols']//256)

# --- structural: every nonzero WeightRef after head shifts by -delta and bytes match ---
n_checked = 0; n_bad = 0
for il in (0, 1, 2, 3, 17, 39):
    base_o = OFF_LAYERS + il*LH; base_n = OFF_LAYERS + il*LH
    for fi, fname in enumerate(LAYER_FIELDS):
        ro, rn = ref(ho, base_o + fi*WREF), ref(hn, base_n + fi*WREF)
        if ro['nbytes'] == 0:
            if rn['nbytes'] != 0: print(f"  MISMATCH layer{il}.{fname} zero->nonzero"); n_bad += 1
            continue
        expect = ro['off'] - delta if ro['off'] > ow_o['off'] else ro['off']
        if rn['off'] != expect or rn['nbytes'] != ro['nbytes'] or rn['qtype'] != ro['qtype']:
            print(f"  REF MISMATCH layer{il}.{fname}: old off={ro['off']} nb={ro['nbytes']} new off={rn['off']} nb={rn['nbytes']} expect off={expect}")
            n_bad += 1; continue
        fo.seek(do_o + ro['off']); bo = fo.read(min(ro['nbytes'], 4096))
        fn.seek(do_n + rn['off']); bn = fn.read(min(rn['nbytes'], 4096))
        if bo != bn:
            print(f"  BYTES MISMATCH layer{il}.{fname}")
            n_bad += 1
        n_checked += 1
print(f"structural: {n_checked} refs checked, {n_bad} bad")

# --- head numeric: dequant old Q6_K row vs new Q4_K row ---
rb_o = 210 * (ow_o['cols']//256); rb_n = 144 * (ow_n['cols']//256)
worst = 0.0
for r in (0, 1, 777, 65536, 123456, 200000, 248319):
    fo.seek(do_o + ow_o['off'] + r*rb_o); q6 = fo.read(rb_o)
    fn.seek(do_n + ow_n['off'] + r*rb_n); q4 = fn.read(rb_n)
    xo = [0.0]*ow_o['cols']; xn = [0.0]*ow_o['cols']
    for b in range(ow_o['cols']//256):
        xo[b*256:(b+1)*256] = deq_q6k(q6[b*210:(b+1)*210])
        xn[b*256:(b+1)*256] = deq_q4k(q4[b*144:(b+1)*144])
    num = sum((a-b)*(a-b) for a, b in zip(xo, xn))
    den = sum(a*a for a in xo)
    rel = math.sqrt(num/den) if den > 0 else 0.0
    worst = max(worst, rel)
    print(f"head row {r}: rel RMS err {rel*100:.2f}%")
print(f"head: worst rel RMS err {worst*100:.2f}%")
print("VERDICT:", "PASS" if n_bad == 0 and worst < 0.06 else "FAIL")
