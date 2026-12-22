
#def GMAX 6
#def SMAX 12
// shared memory: q[SMAX][256] | partial[16 slots][8 keys][33] | p[16][8] | f[16]
#def SP_OFF 12288
#def P_OFF 29184
#def F_OFF 29696

.shared .align 16 .b8 ag2_sm[29760];

#if PAGED
// Paged cache: %pb = base of the page that holds key rows $(first)..+7
// (clamped like the rows themselves to jend - 1). A chunk starts at a
// multiple of 8 and a page holds a multiple of 8 rows, so one look-up
// serves the chunk. The table holds one 64-bit address per page.
#macro PAGE first
    add.u32 %pg, %jend, -1;
    min.u32 %pg, %pg, $(first);
    shr.u32 %pg, %pg, %pshift;
    mul.wide.u32 %off, %pg, 8;
    add.u64 %off, %off, %ptbl;
    ld.global.u64 %pb, [%off];
#endmacro
#endif

// Request key row min(first + warp, jend - 1) (this lane's 8 elements, raw
// f16) into %hn: issued one chunk before it is used, so its DRAM latency
// hides behind the chunk in between instead of stalling every chunk.
#macro KLOAD first
    add.u32 %jj, $(first), %warp;
    add.u32 %c, %jend, -1;
    min.u32 %jj, %jj, %c;
#if PAGED
    #PAGE $(first)
    and.b32 %jj, %jj, %pmask;
#endif
    cvt.u64.u32 %off, %jj;
    mul.lo.u64 %off, %off, %kstride;
    add.u64 %a, %kb, %off;
#if PAGED
    add.u64 %a, %a, %pb;
#endif
    mul.wide.u32 %off, %lane, 2;
    add.u64 %a, %a, %off;
#rep i 0 8
    @%dv$(i) ld.global.u16 %hn$(i), [%a + $(64 * i)];
#endrep
#endmacro

// Request this thread's dim of value rows min(first + w, jend - 1), w < 8
// (raw f16) into %vn, one chunk ahead like the keys.
#macro VLOAD first
#if PAGED
    #PAGE $(first)
#endif
    add.u32 %c, %jend, -1;
#rep wi 0 8
    add.u32 %jj, $(first), $(wi);
    min.u32 %jj, %jj, %c;
#if PAGED
    and.b32 %jj, %jj, %pmask;
#endif
    cvt.u64.u32 %off, %jj;
    mul.lo.u64 %off, %off, %kstride;
    add.u64 %off, %off, %vb;
#if PAGED
    add.u64 %off, %off, %pb;
#endif
    ld.global.u16 %vn$(wi), [%off];
#endrep
#endmacro

#if PAGED
// p_kc / p_vc: byte offsets of this layer's K and V blocks inside a page;
// p_tbl: the sequence's page table; a page holds 1 << p_shift positions.
.visible .entry attention_g2_pg(
    .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_part,
    .param .u32 p_ntok, .param .u32 p_nkv, .param .u32 p_nhead, .param .u32 p_nheadkv,
    .param .u32 p_hd, .param .f32 p_scale, .param .u32 p_nsplit, .param .u32 p_klen,
    .param .u64 p_tbl, .param .u32 p_shift)
{
    .reg .b32 %pg, %pshift, %pmask;
    .reg .b64 %pb, %ptbl;
#else
.visible .entry attention_g2(
    .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_part,
    .param .u32 p_ntok, .param .u32 p_nkv, .param .u32 p_nhead, .param .u32 p_nheadkv,
    .param .u32 p_hd, .param .f32 p_scale, .param .u32 p_nsplit, .param .u32 p_klen)
{
#endif
    .reg .pred %p, %valid, %own, %a2, %lead, %live, %act, %tok1, %two, %dv<8>;
    .reg .f32 %kf<8>;
    .reg .f32 %qv<8>;
    .reg .f32 %v<8>;
    .reg .f32 %acc<$(SMAX)>;
    .reg .b32 %me, %lane, %warp, %hd, %kvh, %sp, %nh, %G, %G2, %j, %jend, %jend0, %jmy, %jj, %c, %t, %u, %r, %base, %g, %w, %gh, %ntok;
    .reg .b64 %kb, %vb, %a, %off, %kstride, %tstride;
    .reg .f32 %f, %ft, %s, %m, %l, %mnew, %pj, %scale, %lnew, %pw<8>;
    .reg .b16 %hh, %hn<8>, %vn<8>;

#if PAGED
    ld.param.u64 %ptbl, [p_tbl];
    ld.param.u32 %pshift, [p_shift];
    mov.u32 %pmask, 1;
    shl.b32 %pmask, %pmask, %pshift;
    add.u32 %pmask, %pmask, -1;
#endif
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %nh, [p_nhead];
    ld.param.f32 %scale, [p_scale];
    mov.u32 %me, %tid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    setp.lt.u32 %own, %me, %hd;
    setp.lt.u32 %a2, %me, 128;       // the four warps that run A2
    shr.u32 %g, %me, 3;              // A2: slot ...
    and.b32 %w, %me, 7;              //     ... and key within the chunk
    mov.u32 %base, ag2_sm;
    ld.param.u32 %t, [p_nsplit];
    mov.u32 %u, %ctaid.x;
    div.u32 %kvh, %u, %t;
    rem.u32 %sp, %u, %t;
    ld.param.u32 %t, [p_nheadkv];
    div.u32 %G, %nh, %t;             // query heads per KV head
    ld.param.u32 %ntok, [p_ntok];
    setp.eq.u32 %two, %ntok, 2;
    mul.lo.u32 %G2, %G, %ntok;       // slots
    setp.lt.u32 %live, %g, %G2;
    and.pred %live, %live, %a2;
    setp.eq.u32 %lead, %w, 0;
    and.pred %lead, %lead, %live;
    setp.ge.u32 %tok1, %g, %G;       // A2: this slot belongs to token 1
    sub.u32 %gh, %g, %G;
    selp.b32 %gh, %gh, %g, %tok1;    // head within the KV head's group

    // key range: [j, jend) for token 1, [j, jend0) for token 0
    ld.param.u32 %t, [p_klen];
    mul.lo.u32 %j, %sp, %t;
    add.u32 %jend, %j, %t;
    ld.param.u32 %t, [p_nkv];
    min.u32 %jend, %jend, %t;        // the last token: keys < n_kv
    sub.u32 %t, %t, %ntok;
    add.u32 %t, %t, 1;
    min.u32 %jend0, %jend, %t;       // token 0: keys < n_kv - n_tok + 1
    selp.b32 %jmy, %jend, %jend0, %tok1;

    // the 2G queries -> shared: q[slot][i] at slot*1024 + 4*i
    mul.lo.u32 %u, %kvh, %G;         // first query head of this KV head
    mul.lo.u32 %t, %u, %hd;
    add.u32 %t, %t, %me;
    mul.wide.u32 %off, %t, 4;
    ld.param.u64 %a, [p_q];
    add.u64 %a, %a, %off;            // token 0, first head, dim me
    mul.wide.u32 %off, %hd, 4;       // one head further
    mul.lo.u32 %t, %nh, %hd;
    mul.wide.u32 %tstride, %t, 4;    // one token further
    shl.b32 %r, %me, 2;
    add.u32 %r, %r, %base;
    mov.u64 %kb, %a;
    // Head dims below 256: step A reads a slot's query at dims past hd too
    // (times a zero key element). Stale shared memory there may hold inf or
    // NaN, and 0 * NaN is NaN: store zeros in both paged and unpaged kernels.
    mov.f32 %s, 0f00000000;
#rep gi 0 GMAX
    setp.le.u32 %p, %G, $(gi);
    @%p bra L_q_done;
    @%own ld.global.f32 %f, [%kb];
    @%own st.shared.f32 [%r + $(gi * 1024)], %f;
    @!%own st.shared.f32 [%r + $(gi * 1024)], %s;
    @!%two bra L_q1_$(gi);
    // token 1's slot gi sits G slots further
    add.u64 %vb, %kb, %tstride;
    @%own ld.global.f32 %ft, [%vb];
    mad.lo.u32 %t, %G, 1024, %r;
    @%own st.shared.f32 [%t + $(gi * 1024)], %ft;
    @!%own st.shared.f32 [%t + $(gi * 1024)], %s;
L_q1_$(gi):
    add.u64 %kb, %kb, %off;
#endrep
L_q_done:
    bar.sync 0;

    // K/V bases of this KV head; row stride in bytes
    mul.lo.u32 %u, %kvh, %hd;
    mul.wide.u32 %off, %u, 2;
    ld.param.u64 %kb, [p_kc];
    add.u64 %kb, %kb, %off;
    ld.param.u64 %vb, [p_vc];
    add.u64 %vb, %vb, %off;
    ld.param.u32 %t, [p_nheadkv];
    mul.lo.u32 %t, %t, %hd;
    mul.wide.u32 %kstride, %t, 2;
    mul.wide.u32 %off, %me, 2;
    add.u64 %vb, %vb, %off;          // this thread's dim of row 0

    // lane L covers dims L, L+32, .. (up to 8 for hd = 256)
#rep i 0 8
    add.u32 %c, %lane, $(32 * i);
    setp.lt.u32 %dv$(i), %c, %hd;
#endrep
    #KLOAD %j
    @!%own bra L_v0_done;
    #VLOAD %j
L_v0_done:

    mov.f32 %m, 0fFF800000;          // -inf   (A2 threads only)
    mov.f32 %l, 0f00000000;
#rep gi 0 SMAX
    mov.f32 %acc$(gi), 0f00000000;
#endrep
    setp.ge.u32 %p, %j, %jend;
    @%p bra L_store;
L_chunk:
    // ---- A: partial dot products of key j + warp with the slots' queries ---
    // this chunk's key row was requested a chunk ago (see KLOAD)
#rep i 0 8
    mov.f32 %kf$(i), 0f00000000;
    @%dv$(i) cvt.f32.f16 %kf$(i), %hn$(i);
#endrep
    add.u32 %t, %j, 8;
    #KLOAD %t
    shl.b32 %r, %lane, 2;
    add.u32 %r, %r, %base;
    mul.lo.u32 %u, %warp, 132;
    shl.b32 %t, %lane, 2;
    add.u32 %u, %u, %t;
    add.u32 %u, %u, %base;           // partial[slot][warp][lane] at SP_OFF + slot*1056 + warp*132 + 4*lane
#rep gi 0 SMAX
    setp.le.u32 %p, %G2, $(gi);
    @%p bra L_a_done;
    // the slot's 8 query elements first, then the FMA chain: a load is not
    // consumed by the very next instruction. (Dims past hd read a neighbour's
    // query or scratch; their key element is 0, so the term is +0.)
#rep i 0 8
    ld.shared.f32 %qv$(i), [%r + $(gi * 1024 + 128 * i)];
#endrep
    mov.f32 %s, 0f00000000;
#rep i 0 8
    fma.rn.f32 %s, %kf$(i), %qv$(i), %s;
#endrep
    st.shared.f32 [%u + $(SP_OFF + gi * 1056)], %s;
#endrep
L_a_done:
    // values for B: thread i owns dim i of V[j .. j+8]. They were requested
    // a chunk ago as well; request the next chunk's now.
    @!%own bra L_v_done;
#rep wi 0 8
    cvt.f32.f16 %v$(wi), %vn$(wi);
#endrep
    add.u32 %t, %j, 8;
    #VLOAD %t
L_v_done:
    bar.sync 0;

    // ---- A2: thread 8*slot + w finishes score (slot, key j+w) --------------
    @!%a2 bra L_a2_done;
    mul.lo.u32 %t, %g, 1056;
    mul.lo.u32 %u, %w, 132;
    add.u32 %t, %t, %u;
    add.u32 %t, %t, %base;           // partial[slot][w][0]
    mov.f32 %s, 0f00000000;
#rep i 0 32
    ld.shared.f32 %ft, [%t + $(SP_OFF + 4 * i)];
    add.f32 %s, %s, %ft;
#endrep
    mul.f32 %s, %s, %scale;
    add.u32 %jj, %j, %w;
    setp.lt.u32 %valid, %jj, %jmy;
    setp.lt.u32 %act, %j, %jmy;      // this chunk has a key of this slot's token
    mov.f32 %f, 0fFF800000;
    selp.f32 %s, %s, %f, %valid;
    mov.f32 %mnew, %s;
#rep st 0 3
    mov.b32 %u, %mnew;
    shfl.sync.bfly.b32 %u, %u, $(4 >> st), 31, 0xffffffff;
    mov.b32 %ft, %u;
    max.f32 %mnew, %mnew, %ft;
#endrep
    max.f32 %mnew, %mnew, %m;
    sub.f32 %f, %m, %mnew;
    #EXP %f, %f
    sub.f32 %pj, %s, %mnew;
    #EXP %pj, %pj
    // a chunk past the token's last key changes nothing: p = 0, f = 1
    selp.f32 %pj, %pj, 0f00000000, %act;
    selp.f32 %f, %f, 0f3F800000, %act;
    mov.f32 %s, %pj;
#rep st 0 3
    mov.b32 %u, %s;
    shfl.sync.bfly.b32 %u, %u, $(4 >> st), 31, 0xffffffff;
    mov.b32 %ft, %u;
    add.f32 %s, %s, %ft;
#endrep
    fma.rn.f32 %lnew, %l, %f, %s;
    selp.f32 %l, %lnew, %l, %act;
    selp.f32 %m, %mnew, %m, %act;
    shl.b32 %t, %me, 2;
    add.u32 %t, %t, %base;
    @%live st.shared.f32 [%t + $(P_OFF)], %pj;
    shl.b32 %t, %g, 2;
    add.u32 %t, %t, %base;
    @%lead st.shared.f32 [%t + $(F_OFF)], %f;
L_a2_done:
    bar.sync 0;

    // ---- B: acc[slot] = acc[slot]*f[slot] + sum_w p[slot][w] * V[j+w][me] ---
    @!%own bra L_b_done;
#rep gi 0 SMAX
    setp.le.u32 %p, %G2, $(gi);
    @%p bra L_b_done;
    ld.shared.f32 %f, [%base + $(F_OFF + 4 * gi)];
    ld.shared.v4.f32 {%pw0, %pw1, %pw2, %pw3}, [%base + $(P_OFF + 32 * gi)];
    ld.shared.v4.f32 {%pw4, %pw5, %pw6, %pw7}, [%base + $(P_OFF + 32 * gi + 16)];
    mul.f32 %acc$(gi), %acc$(gi), %f;
#rep wi 0 8
    fma.rn.f32 %acc$(gi), %pw$(wi), %v$(wi), %acc$(gi);
#endrep
#endrep
L_b_done:
    add.u32 %j, %j, 8;
    setp.lt.u32 %p, %j, %jend;
    @%p bra L_chunk;

L_store:
    // part record of (t, head, split): { m, l, acc[hd] }, head = kvh*G + g
    mul.lo.u32 %t, %kvh, %G;
    ld.param.u32 %u, [p_nsplit];
    mad.lo.u32 %t, %t, %u, %sp;      // record index of token 0, g = 0
    add.u32 %c, %hd, 2;
    mul.lo.u32 %t, %t, %c;
    mul.wide.u32 %off, %t, 4;
    ld.param.u64 %a, [p_part];
    add.u64 %a, %a, %off;
    mul.lo.u32 %t, %u, %c;           // records of one head: nsplit * (hd + 2)
    mul.wide.u32 %kstride, %t, 4;
    mul.lo.u32 %t, %t, %nh;
    mul.wide.u32 %tstride, %t, 4;    // records of one token
    // the lead thread of a slot stores that (token, head)'s (m, l)
    cvt.u64.u32 %off, %gh;
    mul.lo.u64 %off, %off, %kstride;
    add.u64 %off, %off, %a;
    @%tok1 add.u64 %off, %off, %tstride;
    @%lead st.global.f32 [%off], %m;
    @%lead st.global.f32 [%off + 4], %l;
    mul.wide.u32 %off, %me, 4;
    add.u64 %a, %a, %off;
    add.u64 %vb, %a, %tstride;
#rep gi 0 GMAX
    setp.le.u32 %p, %G, $(gi);
    @%p bra L_ret;
    @%own st.global.f32 [%a + 8], %acc$(gi);
    add.u64 %a, %a, %kstride;
#endrep
    // token 1: slots G .. 2G-1 (a jump table by G keeps the registers named)
L_ret:
    @!%two bra L_end;
#rep gv 1 $(GMAX + 1)
    setp.ne.u32 %p, %G, $(gv);
    @%p bra L_t1_$(gv);
#rep gi 0 gv
    @%own st.global.f32 [%vb + 8], %acc$(gv + gi);
    add.u64 %vb, %vb, %kstride;
#endrep
    bra L_end;
L_t1_$(gv):
#endrep
L_end:
    ret;
}
