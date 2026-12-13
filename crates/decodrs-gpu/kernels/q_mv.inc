// Shared pieces of the few-row kernels (q_mv.ptx): entry parameters, the
// owner check and chunk lists, staging of activations, the ordered sums.
// Expects common.inc and qmat.inc, and qmv_sm declared.

// RIDE (ride_mv.ptx): the several-products CTAs come after the routed
// pairs' rows of the grid; MVP: the name prefix of their cols / np / nt.
#def RIDE 0
#def MVP p_
// HCLO (qhc_mv.ptx): the several-products kernels end with q4g_hc_lo's
// arithmetic per product (byte j of p_hcm: 0 none, 1 silu(y * p_inv), 2
// y * p_inv)
#def HCLO 0
// SPLITK: single-launch split-K across grid.y CTAs for skinny dense calls
// (p_ids == 0, np <= nt); partials go to p_sk_part in L2, last CTA via
// self-resetting p_sk_cnt reduces g = 0..ng-1 in exact order (bit-identical).
#def SPLITK 0

#macro MV_MANY_PARAMS name
.visible .entry $(name)(
    .param .u32 p_cols, .param .u32 p_np, .param .u32 p_nt,
    .param .u64 p_o0, .param .u64 p_w0, .param .u64 p_q0, .param .u64 p_d0, .param .u64 p_y0,
    .param .u64 p_o1, .param .u64 p_w1, .param .u64 p_q1, .param .u64 p_d1, .param .u64 p_y1,
    .param .u64 p_o2, .param .u64 p_w2, .param .u64 p_q2, .param .u64 p_d2, .param .u64 p_y2,
    .param .u64 p_o3, .param .u64 p_w3, .param .u64 p_q3, .param .u64 p_d3, .param .u64 p_y3,
    .param .u64 p_o4, .param .u64 p_w4, .param .u64 p_q4, .param .u64 p_d4, .param .u64 p_y4)
#endmacro

#macro MV_MANY_D_PARAMS name
.visible .entry $(name)(
    .param .u32 p_cols, .param .u32 p_np, .param .u32 p_nt,
    .param .u64 p_o0, .param .u64 p_w0, .param .u64 p_q0, .param .u64 p_d0, .param .u64 p_y0,
    .param .u64 p_o1, .param .u64 p_w1, .param .u64 p_q1, .param .u64 p_d1, .param .u64 p_y1,
    .param .u64 p_o2, .param .u64 p_w2, .param .u64 p_q2, .param .u64 p_d2, .param .u64 p_y2,
    .param .u64 p_o3, .param .u64 p_w3, .param .u64 p_q3, .param .u64 p_d3, .param .u64 p_y3,
    .param .u64 p_o4, .param .u64 p_w4, .param .u64 p_q4, .param .u64 p_d4, .param .u64 p_y4,
    .param .u64 p_de0, .param .u64 p_dw0, .param .u64 p_dx0, .param .u64 p_dy0, .param .u64 p_dc0,
    .param .u64 p_de1, .param .u64 p_dw1, .param .u64 p_dx1, .param .u64 p_dy1, .param .u64 p_dc1,
    .param .u64 p_de2, .param .u64 p_dw2, .param .u64 p_dx2, .param .u64 p_dy2, .param .u64 p_dc2)
#endmacro

#macro MV_SITU_PARAMS name
.visible .entry $(name)(
    .param .u64 p_w, .param .u64 p_ms, .param .u64 p_ids, .param .u32 p_nmat,
    .param .u64 p_xq, .param .u64 p_xd, .param .u32 p_xdiv, .param .u64 p_sc,
    .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_np,
    .param .u32 p_nt, .param .f32 p_beta, .param .f32 p_ibeta, .param .f32 p_lbeta,
    .param .f32 p_ilbeta)
#endmacro

// MV_MANY_D_PARAMS plus the products' formats (qmix_mv.ptx: byte j of p_fmt
// is product j's format code)
#macro MV_MIX_PARAMS name
.visible .entry $(name)(
    .param .u32 p_cols, .param .u32 p_np, .param .u32 p_nt,
    .param .u64 p_o0, .param .u64 p_w0, .param .u64 p_q0, .param .u64 p_d0, .param .u64 p_y0,
    .param .u64 p_o1, .param .u64 p_w1, .param .u64 p_q1, .param .u64 p_d1, .param .u64 p_y1,
    .param .u64 p_o2, .param .u64 p_w2, .param .u64 p_q2, .param .u64 p_d2, .param .u64 p_y2,
    .param .u64 p_o3, .param .u64 p_w3, .param .u64 p_q3, .param .u64 p_d3, .param .u64 p_y3,
    .param .u64 p_o4, .param .u64 p_w4, .param .u64 p_q4, .param .u64 p_d4, .param .u64 p_y4,
    .param .u64 p_de0, .param .u64 p_dw0, .param .u64 p_dx0, .param .u64 p_dy0, .param .u64 p_dc0,
    .param .u64 p_de1, .param .u64 p_dw1, .param .u64 p_dx1, .param .u64 p_dy1, .param .u64 p_dc1,
    .param .u64 p_de2, .param .u64 p_dw2, .param .u64 p_dx2, .param .u64 p_dy2, .param .u64 p_dc2,
    .param .u64 p_fmt)
#endmacro

#macro MV_PARAMS name
.visible .entry $(name)(
    .param .u64 p_w, .param .u64 p_ms, .param .u64 p_ids, .param .u32 p_nmat,
    .param .u64 p_xq, .param .u64 p_xd, .param .u32 p_xdiv, .param .u64 p_sc,
    .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_np,
    .param .u32 p_nt)
#endmacro

#macro MV_SK_PARAMS name
.visible .entry $(name)(
    .param .u64 p_w, .param .u64 p_ms, .param .u64 p_ids, .param .u32 p_nmat,
    .param .u64 p_xq, .param .u64 p_xd, .param .u32 p_xdiv, .param .u64 p_sc,
    .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_np,
    .param .u32 p_nt, .param .u32 p_ks, .param .u64 p_sk_part, .param .u64 p_sk_cnt)
#endmacro

// %wp = this lane's weights of group %g (MANY >= 2: groups ng.. are the up
// tile's), %ga = the activation group
#macro GROUP_BASE CELL
#if MANY == 4
    // the four stream tiles: group g of stream s = g / ng, %hstr bytes apart
    div.u32 %hsi, %g, %ng;
    mul.lo.u32 %ga, %hsi, %ng;
    sub.u32 %ga, %g, %ga;
    mul.wide.u32 %off, %hsi, %hstr;
    add.u64 %wp, %wbase, %off;
    mul.wide.u32 %off, %ga, $(CELL);
    add.u64 %wp, %wp, %off;
#else
    mov.u32 %ga, %g;
    mov.u64 %wp, %wbase;
    setp.lt.u32 %p, %g, %ng;
    @%p bra L_gb$(UID);
    sub.u32 %ga, %g, %ng;
    mov.u64 %wp, %wbase2;
L_gb$(UID):
    mul.wide.u32 %off, %ga, $(CELL);
    add.u64 %wp, %wp, %off;
#endif
#endmacro

// %m = this lane's pair q matches the CTA's matrix (dense: always)
#macro MATCH
    setp.lt.u32 %m, %q, %np;
    @%dense bra L_u$(UID)_done;
    mov.u32 %t, %e;
#if MV_FAST
    // pairs of the first window come from %idl (no load)
    shfl.sync.idx.b32 %t, %idl, %q, 31, 0xffffffff;
    setp.lt.u32 %pw, %q, 32;
    @%pw bra L_u$(UID)_cmp;
    mov.u32 %t, %e;
#endif
    @!%m bra L_u$(UID)_cmp;
    mul.wide.u32 %off, %q, 4;
    add.u64 %a, %ids, %off;
    ld.global.nc.u32 %t, [%a];
    min.u32 %t, %t, %nm1;
L_u$(UID)_cmp:
    setp.eq.and.u32 %m, %t, %e, %m;
L_u$(UID)_done:
#endmacro

#macro MV_PROLOGUE CELL, MANY, DENSE
    // MANY: 0 one matrix or experts, 1 several products, 2 experts with
    // the SITU epilogue (gate tile t and up tile t + T, T = rows / 64),
    // 3 the same with the SiLU-GLU epilogue
    .reg .pred %p, %m, %dense;
    .reg .b32 %t, %u, %v, %warp, %lane, %S, %tile, %e, %nm1, %np, %nt, %ng, %cols, %rows, %ngl, %ga;
    .reg .b64 %wbase2;
    .reg .f32 %totu;
    .reg .b32 %xdiv, %cur, %L, %q, %bal, %rank, %need, %g, %tk, %lst, %lsx, %part, %pair, %xr;
    .reg .b32 %stg, %lt, %lc, %xs, %dst, %q<4>;
    .reg .f32 %f<4>, %am, %fd;
    .reg .pred %ps, %pq;
    .reg .b64 %a, %off, %ids, %wbase, %wp, %xq, %xd, %wb0, %ms, %ysel, %scl;
    .reg .pred %pf, %psel;
    .reg .f32 %acc, %tot, %fi, %pr, %fs;
#if SPLITK
    .reg .b32 %sk_g1;
    .reg .b64 %sk_a;
#endif

#if DENSE == 1
    // the first CTAs run the dense products (they then share the first
    // wave instead of trailing it); the quantized tiles come after
    ld.param.u64 %a, [p_de2];
    cvt.u32.u64 %t, %a;
    mov.u32 %u, %ctaid.x;
    setp.lt.u32 %p, %u, %t;
    @%p bra L_dense;
#endif
    mov.u32 %t, %tid.x;
    shr.u32 %warp, %t, 5;
    and.b32 %lane, %t, 31;
    mov.u32 %S, %ntid.x;
    shr.u32 %S, %S, 5;
    mov.u32 %tile, %ctaid.x;
#if DENSE
    ld.param.u64 %a, [p_de2];
    cvt.u32.u64 %t, %a;
    sub.u32 %tile, %tile, %t;
#endif
    ld.param.u32 %np, [$(MVP)np];
    ld.param.u32 %nt, [$(MVP)nt];
    ld.param.u32 %cols, [$(MVP)cols];
    shr.u32 %ng, %cols, 7;
    mov.u32 %ngl, %ng;
#if MANY != 1
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %xdiv, [p_xdiv];
    ld.param.u32 %nm1, [p_nmat];
    sub.u32 %nm1, %nm1, 1;
    ld.param.u64 %ids, [p_ids];
    ld.param.u64 %wb0, [p_w];
    ld.param.u64 %ms, [p_ms];
    ld.param.u64 %xq, [p_xq];
    ld.param.u64 %xd, [p_xd];
    ld.param.u64 %ysel, [p_y];
    ld.param.u64 %scl, [p_sc];
#else
    // several single-matrix products: ctaid.x runs over the tiles of all;
    // product j has tiles [end_{j-1}, end_j) (p_o: end | rows << 32)
#if RIDE
    // ride_mv.ptx: tile (ctaid.y - routed pairs) * nctaid.x + ctaid.x
    ld.param.u32 %t, [p_np];
    mov.u32 %u, %ctaid.y;
    sub.u32 %u, %u, %t;
    mov.u32 %v, %nctaid.x;
    mad.lo.u32 %tile, %u, %v, %tile;
#endif
    mov.u32 %xdiv, 1;
    mov.u32 %nm1, 0;
    mov.u64 %ids, 0;
    mov.u64 %ms, 0;
    mov.u64 %scl, 0;
    mov.u32 %u, 0;
    setp.ne.u32 %pf, 0, 0;
#if HCLO
    .reg .b32 %hcj;
    mov.u32 %hcj, 0;
#endif
#rep j 0 5
    ld.param.u64 %a, [p_o$(j)];
    cvt.u32.u64 %v, %a;
    setp.lt.u32 %psel, %tile, %v;
    setp.eq.and.u32 %psel, 0, 0, %psel;
    @%pf setp.ne.u32 %psel, 0, 0;
    @%psel shr.u64 %a, %a, 32;
    @%psel cvt.u32.u64 %rows, %a;
    @%psel ld.param.u64 %wb0, [p_w$(j)];
    @%psel ld.param.u64 %xq, [p_q$(j)];
    @%psel ld.param.u64 %xd, [p_d$(j)];
    @%psel ld.param.u64 %ysel, [p_y$(j)];
    @%psel sub.u32 %tile, %tile, %u;
#if HCLO
    @%psel mov.u32 %hcj, $(j);
#endif
    @%psel setp.eq.u32 %pf, 0, 0;
    mov.u32 %u, %v;
#endrep
#endif
    setp.eq.u64 %dense, %ids, 0;
    mov.u32 %e, 0;
    mov.u32 %cur, 0;
    @%dense bra L_owner;
    // the owner pair, its matrix, and whether a lower pair has it
    mov.u32 %cur, %ctaid.y;
#if MV_FAST
    // one load for the first window of ids (pair = lane; past the end: an
    // id no pair has) serves e, the owner check and the first gather
    .reg .b32 %idl;
    .reg .pred %pw;
    mov.u32 %idl, 0xFFFFFFFF;
    setp.lt.u32 %p, %lane, %np;
    mul.wide.u32 %off, %lane, 4;
    add.u64 %a, %ids, %off;
    @%p ld.global.nc.u32 %idl, [%a];
    @%p min.u32 %idl, %idl, %nm1;
    shfl.sync.idx.b32 %e, %idl, %cur, 31, 0xffffffff;
    setp.lt.u32 %p, %cur, 32;
    @%p bra L_e_known;
#endif
    mul.wide.u32 %off, %cur, 4;
    add.u64 %a, %ids, %off;
    ld.global.nc.u32 %e, [%a];
    min.u32 %e, %e, %nm1;
#if MV_FAST
L_e_known:
#endif
    mov.u32 %u, 0;
L_lower:
    setp.ge.u32 %p, %u, %cur;
    @%p bra L_owner;
    add.u32 %q, %u, %lane;
    #MATCH
    setp.lt.and.u32 %m, %q, %cur, %m;
    vote.sync.any.pred %p, %m, 0xffffffff;
    @%p bra L_exit;
    add.u32 %u, %u, 32;
    bra.uni L_lower;
L_owner:
    // matrix and tile base
    mov.u64 %wbase, %wb0;
    mov.u64 %off, %ms;
    cvt.u64.u32 %a, %e;
    mul.lo.u64 %off, %off, %a;
    add.u64 %wbase, %wbase, %off;
#if MANY == 4
    // HC post (qhc_mv.ptx): stream s's tile is s * rows / 128 tiles further
    .reg .b32 %hsi, %hstr;
    shl.b32 %ngl, %ng, 2;
    shr.u32 %t, %rows, 7;
    mul.lo.u32 %t, %t, %ng;
    mul.lo.u32 %hstr, %t, $(CELL);
#else
#if MANY >= 2
    // up tile: T = rows / 64 tiles further
    shl.b32 %ngl, %ng, 1;
    shr.u32 %t, %rows, 6;
    add.u32 %t, %t, %tile;
    mul.lo.u32 %t, %t, %ng;
    mul.wide.u32 %off, %t, $(CELL);
    add.u64 %wbase2, %wbase, %off;
    mul.wide.u32 %off, %lane, 16;
    add.u64 %wbase2, %wbase2, %off;
#endif
#endif
    mul.lo.u32 %t, %tile, %ng;
    mul.wide.u32 %off, %t, $(CELL);
    add.u64 %wbase, %wbase, %off;
    mul.wide.u32 %off, %lane, 16;
    add.u64 %wbase, %wbase, %off;
    // shared: lists of this warp, group sums
    mad.lo.u32 %u, %nt, 144, 256;
    mov.u32 %lst, qmv_sm;
    mad.lo.u32 %lst, %warp, %u, %lst;
    add.u32 %lsx, %lst, 128;
    add.u32 %stg, %lst, 256;
    mov.u32 %part, qmv_sm;
    mad.lo.u32 %part, %S, %u, %part;
    // staging lanes: pair lane / 9 of a pass of three, 16-byte piece lane % 9
    div.u32 %lt, %lane, 9;
    rem.u32 %lc, %lane, 9;

L_chunk:
    // gather up to nt pairs from %cur on into the list (pair, x row * cols)
    mov.u32 %L, 0;
L_gather:
    setp.ge.u32 %p, %cur, %np;
    setp.ge.or.u32 %p, %L, %nt, %p;
    @%p bra L_gathered;
    add.u32 %q, %cur, %lane;
    #MATCH
    mov.u32 %t, %lanemask_lt;
    vote.sync.ballot.b32 %bal, %m, 0xffffffff;
    and.b32 %t, %t, %bal;
    popc.b32 %rank, %t;
    sub.u32 %need, %nt, %L;
    setp.lt.and.u32 %m, %rank, %need, %m;
    @!%m bra L_g_skip;
    add.u32 %t, %L, %rank;
    shl.b32 %t, %t, 2;
    add.u32 %v, %lst, %t;
    st.shared.u32 [%v], %q;
    div.u32 %xr, %q, %xdiv;
    mul.lo.u32 %xr, %xr, %cols;
    add.u32 %v, %lsx, %t;
    st.shared.u32 [%v], %xr;
L_g_skip:
    vote.sync.ballot.b32 %bal, %m, 0xffffffff;
    popc.b32 %t, %bal;
    add.u32 %L, %L, %t;
    // list not full: every match of the window was taken, next window;
    // else resume after the last one taken
    setp.lt.u32 %p, %L, %nt;
    @%p bra L_g_all;
    bfind.u32 %u, %bal;
    add.u32 %u, %u, 1;
    add.u32 %cur, %cur, %u;
    bra.uni L_gather;
L_g_all:
    add.u32 %cur, %cur, 32;
    bra.uni L_gather;
L_gathered:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p, %L, 0;
    @%p bra L_exit;
#if SPLITK
    ld.param.u32 %t, [p_ks];
    add.u32 %u, %ngl, %t;
    sub.u32 %u, %u, 1;
    div.u32 %u, %u, %t;
    mov.u32 %v, %ctaid.y;
    mul.lo.u32 %g, %v, %u;
    add.u32 %sk_g1, %g, %u;
    min.u32 %sk_g1, %sk_g1, %ngl;
    add.u32 %g, %g, %warp;
L_group:
    setp.ge.u32 %p, %g, %sk_g1;
    @%p bra L_sum;
#else
    mov.u32 %g, %warp;
L_group:
    setp.ge.u32 %p, %g, %ngl;
    @%p bra L_sum;
#endif
#endmacro

// after the group loop body: next group of this warp, then the ordered sums
#macro MV_EPILOGUE MANY
    add.u32 %g, %g, %S;
    bra.uni L_group;
L_sum:
#if SPLITK
    membar.gl;
    bar.sync 0;
    mov.u32 %t, %tid.x;
    setp.ne.u32 %p, %t, 0;
    @%p bra L_sk_wait;
    ld.param.u64 %a, [p_sk_cnt];
    mov.u32 %t, %ctaid.x;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    atom.global.add.u32 %u, [%a], 1;
    ld.param.u32 %v, [p_ks];
    sub.u32 %v, %v, 1;
    setp.eq.u32 %p, %u, %v;
    selp.u32 %u, 1, 0, %p;
    @%p st.global.u32 [%a], 0;
    st.shared.u32 [%part], %u;
L_sk_wait:
    bar.sync 0;
    ld.shared.u32 %u, [%part];
    setp.eq.u32 %p, %u, 0;
    @%p bra L_exit;
    membar.gl;
    mov.u32 %tk, %warp;
L_sum_t:
    setp.ge.u32 %p, %tk, %L;
    @%p bra L_sum_done;
    mov.f32 %tot, 0f00000000;
    mov.u32 %t, %ctaid.x;
    mad.lo.u32 %t, %t, %nt, %tk;
    mul.lo.u32 %t, %t, %ngl;
    mad.lo.u32 %t, %t, 32, %lane;
    mul.wide.u32 %off, %t, 4;
    ld.param.u64 %sk_a, [p_sk_part];
    add.u64 %sk_a, %sk_a, %off;
    mov.u32 %g, 0;
L_sum_g8:
    add.u32 %u, %g, 8;
    setp.gt.u32 %p, %u, %ng;
    @%p bra L_sum_g;
    .reg .f32 %skf<8>;
#rep k 0 8
    ld.global.cg.f32 %skf$(k), [%sk_a + $(k * 128)];
#endrep
#rep k 0 8
    add.rn.f32 %tot, %tot, %skf$(k);
#endrep
    add.u64 %sk_a, %sk_a, 1024;
    add.u32 %g, %g, 8;
    bra.uni L_sum_g8;
L_sum_g:
    setp.ge.u32 %p, %g, %ng;
    @%p bra L_sum_g_done;
    ld.global.cg.f32 %fi, [%sk_a];
    add.rn.f32 %tot, %tot, %fi;
    add.u64 %sk_a, %sk_a, 128;
    add.u32 %g, %g, 1;
    bra.uni L_sum_g;
L_sum_g_done:
#else
    bar.sync 0;
    mov.u32 %tk, %warp;
L_sum_t:
    setp.ge.u32 %p, %tk, %L;
    @%p bra L_sum_done;
    mov.f32 %tot, 0f00000000;
    // part[(g * nt + tk) * 32 + lane], g = 0..ng-1
    mad.lo.u32 %t, %tk, 32, %lane;
    shl.b32 %t, %t, 2;
    add.u32 %v, %part, %t;
    shl.b32 %u, %nt, 7;
    mov.u32 %g, 0;
L_sum_g:
    ld.shared.f32 %fi, [%v];
    add.rn.f32 %tot, %tot, %fi;
    add.u32 %v, %v, %u;
    add.u32 %g, %g, 1;
    setp.lt.u32 %p, %g, %ng;
    @%p bra L_sum_g;
#endif
#if MANY == 4
    #MV_HCPOST
#else
#if MANY >= 2
    // the up half: groups ng .. 2 ng - 1, in order
    mov.f32 %totu, 0f00000000;
L_sum_u:
    ld.shared.f32 %fi, [%v];
    add.rn.f32 %totu, %totu, %fi;
    add.u32 %v, %v, %u;
    add.u32 %g, %g, 1;
    setp.lt.u32 %p, %g, %ngl;
    @%p bra L_sum_u;
#endif
    mov.u64 %a, %scl;
    setp.eq.u64 %p, %a, 0;
    @%p bra L_noscale;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %a, %off;
    ld.global.nc.f32 %fi, [%a];
    mul.rn.f32 %tot, %tot, %fi;
#if MANY >= 2
    mul.rn.f32 %totu, %totu, %fi;
#endif
L_noscale:
#if MANY == 2
    // SITU of (gate, up), inkg_situ's instructions: act[pair][j], j < rows / 2
    #MV_SITU
#else
#if MANY == 3
    // silu(gate) * up, silu_mul's instructions: act[pair][j], j < rows / 2
    #MV_GLU
#else
#if MANY == 5
    // gelu_tanh(gate) * up, g4_geglu_rows's instructions: act[pair][j], j < rows / 2
    #MV_GEGLU
#else
    mad.lo.u32 %t, %tile, 32, %lane;
    setp.ge.u32 %p, %t, %rows;
    @%p bra L_sum_next;
    shl.b32 %u, %tk, 2;
    add.u32 %u, %u, %lst;
    ld.shared.u32 %pair, [%u];
    mad.lo.u32 %t, %pair, %rows, %t;
    mov.u64 %a, %ysel;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
#if HCLO
    #MV_HCLO
#endif
    st.global.f32 [%a], %tot;
#endif
#endif
#endif
#endif
L_sum_next:
    add.u32 %tk, %tk, %S;
    bra.uni L_sum_t;
L_sum_done:
#if SPLITK
    bra.uni L_exit;
#else
    bar.sync 0;
    bra.uni L_chunk;
#endif
L_exit:
    ret;
#endmacro


// tot = situ(tot, totu) (beta, lbeta from the parameters), stored at
// act[pair][tile * 32 + lane] (row stride rows / 2)
#macro MV_SITU
    .reg .f32 %sy, %ss, %sc, %sic, %sfa, %sfe, %sft, %sfu;
    .reg .pred %sq;
    ld.param.f32 %sc, [p_beta];
    ld.param.f32 %sic, [p_ibeta];
    #SOFTCAP %sy, %tot, %sic, %sc, %sfa, %sfe, %sft, %sfu, %sq
    #SIGMOID %ss, %tot, %sfe
    mul.rn.f32 %sy, %sy, %ss;
    ld.param.f32 %sc, [p_lbeta];
    ld.param.f32 %sic, [p_ilbeta];
    #SOFTCAP %ss, %totu, %sic, %sc, %sfa, %sfe, %sft, %sfu, %sq
    setp.gt.f32 %sq, %sc, 0f00000000;
    @!%sq mov.f32 %ss, %totu;
    mul.rn.f32 %sy, %sy, %ss;
    shr.u32 %v, %rows, 1;
    mad.lo.u32 %t, %tile, 32, %lane;
    setp.ge.u32 %p, %t, %v;
    @%p bra L_sum_next;
    shl.b32 %u, %tk, 2;
    add.u32 %u, %u, %lst;
    ld.shared.u32 %pair, [%u];
    mad.lo.u32 %t, %pair, %v, %t;
    mov.u64 %a, %ysel;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    st.global.f32 [%a], %sy;
#endmacro

// tot = silu(tot) * totu exactly as elem.ptx's silu_mul computes it, stored
// at act[pair][tile * 32 + lane] (row stride rows / 2)
#macro MV_GLU
    .reg .f32 %ge;
    #EXPNEG %ge, %tot
    add.f32 %ge, %ge, $(f32 1.0);
    div.rn.f32 %tot, %tot, %ge;
    mul.f32 %tot, %tot, %totu;
    shr.u32 %v, %rows, 1;
    mad.lo.u32 %t, %tile, 32, %lane;
    setp.ge.u32 %p, %t, %v;
    @%p bra L_sum_next;
    shl.b32 %u, %tk, 2;
    add.u32 %u, %u, %lst;
    ld.shared.u32 %pair, [%u];
    mad.lo.u32 %t, %pair, %v, %t;
    mov.u64 %a, %ysel;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    st.global.f32 [%a], %tot;
#endmacro

// tot = gelu_tanh(tot) * totu exactly as gemma_fused.ptx's g4_geglu_rows
// computes it, stored at act[pair][tile * 32 + lane] (row stride rows / 2)
#macro MV_GEGLU
    .reg .f32 %gz, %ge;
    mul.f32 %gz, %tot, %tot;
    fma.rn.f32 %gz, %gz, $(f32 0.044715), $(f32 1.0);
    mul.f32 %gz, %gz, %tot;
    mul.f32 %gz, %gz, $(f32 1.5957691216057308);
    #EXPNEG %ge, %gz
    add.f32 %ge, %ge, $(f32 1.0);
    div.rn.f32 %tot, %tot, %ge;
    mul.f32 %tot, %tot, %totu;
    shr.u32 %v, %rows, 1;
    mad.lo.u32 %t, %tile, 32, %lane;
    setp.ge.u32 %p, %t, %v;
    @%p bra L_sum_next;
    shl.b32 %u, %tk, 2;
    add.u32 %u, %u, %lst;
    ld.shared.u32 %pair, [%u];
    mad.lo.u32 %t, %pair, %v, %t;
    mov.u64 %a, %ysel;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    st.global.f32 [%a], %tot;
#endmacro

// The dense products of a *_many_d launch (ink_linear_small's arithmetic:
// inkg_dot.inc's summation order, its big variant, one warp per output):
// product j has CTAs [de_{j-1}, de_j) of the grid's first de_2 (de_{-1} =
// 0; the quantized products' tiles follow), output o = (CTA - start) * warps + warp, all rows in
// tiles of RT. In its own scope: inkg_dot.inc's register names.
#macro MV_DENSE
L_dense:
{
    #DOT_REGS
    .reg .b32 %cx, %start, %end, %rows, %nw;
    .reg .b64 %e, %y, %cc;
    mov.u32 %c, %tid.x;
    and.b32 %lane, %c, 31;
    shr.u32 %warp, %c, 5;
    mov.u32 %nw, %ntid.x;
    shr.u32 %nw, %nw, 5;
    mov.u32 %cx, %ctaid.x;
    mov.u32 %start, 0;
#rep j 0 3
    ld.param.u64 %e, [p_de$(j)];
    cvt.u32.u64 %end, %e;
    setp.lt.u32 %p, %cx, %end;
    @%p bra L_dsel$(j);
    mov.u32 %start, %end;
#endrep
    bra.uni L_ddone;
#rep j 0 3
L_dsel$(j):
    ld.param.u64 %wp, [p_dw$(j)];
    ld.param.u64 %x, [p_dx$(j)];
    ld.param.u64 %y, [p_dy$(j)];
    ld.param.u64 %cc, [p_dc$(j)];
    bra.uni L_dgo;
#endrep
L_dgo:
    shr.u64 %e, %e, 32;
    cvt.u32.u64 %rows, %e;
    cvt.u32.u64 %cols, %cc;
    shr.u64 %cc, %cc, 32;
    cvt.u32.u64 %c, %cc;
    setp.ne.u32 %isbf, %c, 0;
    sub.u32 %o, %cx, %start;
    mad.lo.u32 %o, %o, %nw, %warp;
    setp.ge.u32 %p, %o, %rows;
    @%p bra L_ddone;
    mul.wide.u32 %wa, %o, %cols;
    shl.b64 %wa, %wa, 2;
    @%isbf shr.b64 %wa, %wa, 1;
    add.u64 %wp, %wp, %wa;
    ld.param.u32 %nr, [p_np];
    #SLICE_GEOM
    mov.u32 %t0, 0;
L_dt:
    setp.ge.u32 %p, %t0, %nr;
    @%p bra L_ddone;
    #ROW_PREDS %cols
    #DOT_BIG L_dd, 0
    setp.ne.u32 %p, %lane, 0;
    @%p bra L_dnext;
    mad.lo.u32 %c, %t0, %rows, %o;
    mul.wide.u32 %wa, %c, 4;
    add.u64 %wa, %y, %wa;
    mul.wide.u32 %xa, %rows, 4;
#rep r 0 RT
    @%pr$(r) st.global.f32 [%wa], %tot$(r);
    add.u64 %wa, %wa, %xa;
#endrep
L_dnext:
    add.u32 %t0, %t0, $(RT);
    bra.uni L_dt;
L_ddone:
    ret;
}
#endmacro
