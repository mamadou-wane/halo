/* Parallel exact-parity TRL BFD / BFD-split packer over Arrow list columns. */
#include "native_bpe_internal.h"

/* Parallel exact-parity TRL BFD / BFD-split packer with O(N) stable counting sort & intrusive FIFO bin lists. */
typedef struct {
    int32_t *row_lengths;
    int32_t *sl_counts;
    size_t num_rows;
    int32_t *sl_vals;
    size_t total_sl;
    uint8_t **col_bytes;
    size_t *col_byte_lens;
} PackedBatch;

typedef struct {
    int64_t num_rows;
    int64_t total_tokens;
    int64_t total_seq_lengths;
    int32_t num_cols;
    int32_t *elem_sizes;
    PackedBatch *batches;
    size_t num_batches;
} PackedRunResult;

typedef struct {
    int64_t row;
    int32_t offset_in_row;
    int32_t len;
} Frag;

typedef struct {
    int64_t num_rows;
    int32_t seq_length;
    int32_t batch_size;
    int32_t split_overflow;
    int32_t num_cols;
    const void *const *col_offsets;
    const int32_t *col_offsets_is_i64;
    const int64_t *col_array_offsets;
    const void *const *col_values;
    const int32_t *col_elem_sizes;
    PackedRunResult *res;
    _Atomic int64_t next_batch;
} PackCtx;

static inline int64_t pack_get_off(const PackCtx *ctx, int32_t col, int64_t row) {
    int64_t idx = row + ctx->col_array_offsets[col];
    if (ctx->col_offsets_is_i64[col]) return ((const int64_t *)ctx->col_offsets[col])[idx];
    return ((const int32_t *)ctx->col_offsets[col])[idx];
}

static inline void seg_add(int32_t *tree, int32_t n, int32_t val) {
    int32_t idx = val + n;
    tree[idx] = val;
    for (idx >>= 1; idx > 0; idx >>= 1) {
        int32_t a = tree[idx << 1], b = tree[(idx << 1) | 1];
        tree[idx] = a > b ? a : b;
    }
}

static inline void seg_remove(int32_t *tree, int32_t n, int32_t val) {
    int32_t idx = val + n;
    tree[idx] = -1;
    for (idx >>= 1; idx > 0; idx >>= 1) {
        int32_t a = tree[idx << 1], b = tree[(idx << 1) | 1];
        tree[idx] = a > b ? a : b;
    }
}

static inline int32_t seg_search(const int32_t *tree, int32_t n, int32_t target) {
    int32_t idx = 1;
    while (idx < n) {
        int32_t left = idx << 1;
        idx = (tree[left] >= target) ? left : (left | 1);
    }
    return tree[idx];
}

static void pack_worker(int32_t tid, void *arg) {
    (void)tid;
    PackCtx *ctx = (PackCtx *)arg;
    const int32_t S = ctx->seq_length;
    int32_t seg_n = 1;
    while (seg_n <= S) seg_n <<= 1;
    int32_t *tree = (int32_t *)malloc((size_t)(2 * seg_n) * sizeof(int32_t));
    for (int32_t i = 0; i < 2 * seg_n; ++i) tree[i] = -1;

    int32_t *len_count = (int32_t *)calloc((size_t)(S + 1), sizeof(int32_t));
    int32_t *len_pos = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    int32_t *sp_head = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    int32_t *sp_tail = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    for (int32_t i = 0; i <= S; ++i) sp_head[i] = sp_tail[i] = -1;

    size_t frag_cap = (size_t)ctx->batch_size + 64;
    Frag *frags = (Frag *)malloc(frag_cap * sizeof(Frag));
    int32_t *order = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_next = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_len = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_cnt = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_fhead = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_ftail = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *touched_sp = (int32_t *)malloc(frag_cap * sizeof(int32_t));

    while (true) {
        int64_t bid = atomic_fetch_add_explicit(&ctx->next_batch, 1, memory_order_relaxed);
        if (bid >= (int64_t)ctx->res->num_batches) break;
        int64_t r_start = bid * ctx->batch_size;
        int64_t r_end = r_start + ctx->batch_size;
        if (r_end > ctx->num_rows) r_end = ctx->num_rows;

        size_t n_frags = 0;
        for (int64_t r = r_start; r < r_end; ++r) {
            int64_t len = pack_get_off(ctx, 0, r + 1) - pack_get_off(ctx, 0, r);
            if (len <= 0) continue;
            if (!ctx->split_overflow) {
                int32_t flen = (int32_t)(len > S ? S : len);
                if (n_frags >= frag_cap) {
                    frag_cap *= 2;
                    frags = (Frag *)realloc(frags, frag_cap * sizeof(Frag));
                    order = (int32_t *)realloc(order, frag_cap * sizeof(int32_t));
                    bin_next = (int32_t *)realloc(bin_next, frag_cap * sizeof(int32_t));
                    bin_len = (int32_t *)realloc(bin_len, frag_cap * sizeof(int32_t));
                    bin_cnt = (int32_t *)realloc(bin_cnt, frag_cap * sizeof(int32_t));
                    bin_fhead = (int32_t *)realloc(bin_fhead, frag_cap * sizeof(int32_t));
                    bin_ftail = (int32_t *)realloc(bin_ftail, frag_cap * sizeof(int32_t));
                    frag_next = (int32_t *)realloc(frag_next, frag_cap * sizeof(int32_t));
                    touched_sp = (int32_t *)realloc(touched_sp, frag_cap * sizeof(int32_t));
                }
                frags[n_frags++] = (Frag){r, 0, flen};
                ++len_count[flen];
            } else {
                for (int64_t off = 0; off < len; off += S) {
                    int32_t flen = (int32_t)((len - off) > S ? S : (len - off));
                    if (n_frags >= frag_cap) {
                        frag_cap *= 2;
                        frags = (Frag *)realloc(frags, frag_cap * sizeof(Frag));
                        order = (int32_t *)realloc(order, frag_cap * sizeof(int32_t));
                        bin_next = (int32_t *)realloc(bin_next, frag_cap * sizeof(int32_t));
                        bin_len = (int32_t *)realloc(bin_len, frag_cap * sizeof(int32_t));
                        bin_cnt = (int32_t *)realloc(bin_cnt, frag_cap * sizeof(int32_t));
                        bin_fhead = (int32_t *)realloc(bin_fhead, frag_cap * sizeof(int32_t));
                        bin_ftail = (int32_t *)realloc(bin_ftail, frag_cap * sizeof(int32_t));
                        frag_next = (int32_t *)realloc(frag_next, frag_cap * sizeof(int32_t));
                        touched_sp = (int32_t *)realloc(touched_sp, frag_cap * sizeof(int32_t));
                    }
                    frags[n_frags++] = (Frag){r, (int32_t)off, flen};
                    ++len_count[flen];
                }
            }
        }
        if (n_frags == 0) continue;

        /* O(N) stable descending counting sort matching Arrow's stable sort(descending, by=length). */
        int32_t cursor = 0;
        for (int32_t L = S; L >= 1; --L) {
            len_pos[L] = cursor;
            cursor += len_count[L];
            len_count[L] = 0;
        }
        for (size_t i = 0; i < n_frags; ++i) {
            order[len_pos[frags[i].len]++] = (int32_t)i;
        }

        int32_t nb = 0;
        size_t n_touched = 0;
        seg_add(tree, seg_n, S);

        for (size_t k = 0; k < n_frags; ++k) {
            int32_t fidx = order[k];
            int32_t flen = frags[fidx].len;
            int32_t space = seg_search(tree, seg_n, flen);
            int32_t b_id;
            if (space < S) {
                b_id = sp_head[space];
                sp_head[space] = bin_next[b_id];
                if (sp_head[space] < 0) {
                    sp_tail[space] = -1;
                    seg_remove(tree, seg_n, space);
                }
            } else {
                b_id = nb++;
                bin_len[b_id] = 0;
                bin_cnt[b_id] = 0;
                bin_fhead[b_id] = -1;
                bin_ftail[b_id] = -1;
            }
            frag_next[fidx] = -1;
            if (bin_fhead[b_id] < 0) bin_fhead[b_id] = bin_ftail[b_id] = fidx;
            else { frag_next[bin_ftail[b_id]] = fidx; bin_ftail[b_id] = fidx; }
            bin_len[b_id] += flen;
            bin_cnt[b_id] += 1;

            int32_t rem = space - flen;
            if (rem > 0) {
                bin_next[b_id] = -1;
                if (sp_head[rem] < 0) {
                    touched_sp[n_touched++] = rem;
                    seg_add(tree, seg_n, rem);
                    sp_head[rem] = sp_tail[rem] = b_id;
                } else {
                    bin_next[sp_tail[rem]] = b_id;
                    sp_tail[rem] = b_id;
                }
            }
        }
        for (size_t t = 0; t < n_touched; ++t) {
            int32_t sp = touched_sp[t];
            if (sp_head[sp] >= 0) {
                sp_head[sp] = sp_tail[sp] = -1;
                seg_remove(tree, seg_n, sp);
            }
        }

        PackedBatch *out = &ctx->res->batches[bid];
        out->num_rows = (size_t)nb;
        out->row_lengths = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        out->sl_counts = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        out->sl_vals = (int32_t *)malloc(n_frags * sizeof(int32_t));
        out->total_sl = n_frags;
        int64_t batch_toks = 0;
        size_t sl_w = 0;
        for (int32_t b = 0; b < nb; ++b) {
            out->row_lengths[b] = bin_len[b];
            out->sl_counts[b] = bin_cnt[b];
            batch_toks += bin_len[b];
            for (int32_t fidx = bin_fhead[b]; fidx >= 0; fidx = frag_next[fidx]) {
                out->sl_vals[sl_w++] = frags[fidx].len;
            }
        }
        out->col_bytes = (uint8_t **)calloc((size_t)ctx->num_cols, sizeof(uint8_t *));
        out->col_byte_lens = (size_t *)calloc((size_t)ctx->num_cols, sizeof(size_t));
        for (int32_t c = 0; c < ctx->num_cols; ++c) {
            int32_t es = ctx->col_elem_sizes[c];
            size_t total_b = (size_t)batch_toks * (size_t)es;
            uint8_t *dst = (uint8_t *)malloc(total_b ? total_b : 1);
            out->col_bytes[c] = dst;
            out->col_byte_lens[c] = total_b;
            const uint8_t *src_base = (const uint8_t *)ctx->col_values[c];
            uint8_t *wp = dst;
            for (int32_t b = 0; b < nb; ++b) {
                for (int32_t fidx = bin_fhead[b]; fidx >= 0; fidx = frag_next[fidx]) {
                    const Frag *f = &frags[fidx];
                    int64_t elem_start = pack_get_off(ctx, c, f->row) + f->offset_in_row;
                    size_t nbytes = (size_t)f->len * (size_t)es;
                    memcpy(wp, src_base + elem_start * es, nbytes);
                    wp += nbytes;
                }
            }
        }
    }

    free(tree); free(len_count); free(len_pos); free(sp_head); free(sp_tail);
    free(frags); free(order); free(bin_next); free(bin_len); free(bin_cnt);
    free(bin_fhead); free(bin_ftail); free(frag_next); free(touched_sp);
}

HALO_EXPORT void *pack_bfd_arrow(
    int64_t num_rows,
    int32_t seq_length,
    int32_t batch_size,
    int32_t split_overflow,
    int32_t num_cols,
    const void *const *col_offsets,
    const int32_t *col_offsets_is_i64,
    const int64_t *col_array_offsets,
    const void *const *col_values,
    const int32_t *col_elem_sizes,
    int32_t num_threads
) {
    PackedRunResult *res = (PackedRunResult *)calloc(1, sizeof(PackedRunResult));
    res->num_cols = num_cols;
    res->elem_sizes = (int32_t *)malloc((size_t)num_cols * sizeof(int32_t));
    memcpy(res->elem_sizes, col_elem_sizes, (size_t)num_cols * sizeof(int32_t));
    if (num_rows <= 0 || seq_length <= 0 || batch_size <= 0) return res;

    int64_t num_batches = (num_rows + batch_size - 1) / batch_size;
    res->num_batches = (size_t)num_batches;
    res->batches = (PackedBatch *)calloc((size_t)num_batches, sizeof(PackedBatch));
    int32_t nt = num_threads < 1 ? 1 : (num_threads > num_batches ? (int32_t)num_batches : num_threads);

    PackCtx ctx = {
        num_rows, seq_length, batch_size, split_overflow, num_cols,
        col_offsets, col_offsets_is_i64, col_array_offsets, col_values, col_elem_sizes, res, 0
    };
    atomic_init(&ctx.next_batch, 0);
    run_parallel(nt, pack_worker, &ctx);

    for (size_t b = 0; b < res->num_batches; ++b) {
        res->num_rows += (int64_t)res->batches[b].num_rows;
        res->total_seq_lengths += (int64_t)res->batches[b].total_sl;
        for (size_t i = 0; i < res->batches[b].num_rows; ++i) res->total_tokens += res->batches[b].row_lengths[i];
    }
    return res;
}

HALO_EXPORT int64_t pack_result_num_rows(void *r) { return ((PackedRunResult *)r)->num_rows; }
HALO_EXPORT int64_t pack_result_total_tokens(void *r) { return ((PackedRunResult *)r)->total_tokens; }
HALO_EXPORT int64_t pack_result_total_seq_lengths(void *r) { return ((PackedRunResult *)r)->total_seq_lengths; }

typedef struct {
    const PackedRunResult *res;
    const int64_t *batch_tok_off;
    const int64_t *batch_sl_off;
    int32_t *out_sl_vals;
    void **out_col_bufs;
    int32_t nthreads;
} PackMatCtx;

static void pack_mat_worker(int32_t tid, void *arg) {
    PackMatCtx *ctx = (PackMatCtx *)arg;
    for (size_t b = (size_t)tid; b < ctx->res->num_batches; b += (size_t)ctx->nthreads) {
        const PackedBatch *batch = &ctx->res->batches[b];
        if (batch->total_sl > 0) {
            memcpy(ctx->out_sl_vals + ctx->batch_sl_off[b], batch->sl_vals, batch->total_sl * sizeof(int32_t));
        }
        for (int32_t c = 0; c < ctx->res->num_cols; ++c) {
            if (batch->col_byte_lens && batch->col_byte_lens[c] > 0) {
                int32_t es = ctx->res->elem_sizes[c];
                memcpy(
                    (uint8_t *)ctx->out_col_bufs[c] + ctx->batch_tok_off[b] * es,
                    batch->col_bytes[c],
                    batch->col_byte_lens[c]
                );
            }
        }
    }
}

HALO_EXPORT void pack_result_materialize(
    void *r_ptr,
    int64_t *out_val_offsets,
    int32_t *out_sl_offsets,
    int32_t *out_sl_vals,
    void **out_col_bufs,
    int32_t num_threads
) {
    const PackedRunResult *res = (const PackedRunResult *)r_ptr;
    size_t nb = res->num_batches;
    int64_t *batch_tok_off = (int64_t *)calloc(nb + 1, sizeof(int64_t));
    int64_t *batch_sl_off = (int64_t *)calloc(nb + 1, sizeof(int64_t));
    int64_t row_idx = 0, tok_cur = 0;
    int32_t sl_cur = 0;
    out_val_offsets[0] = 0;
    out_sl_offsets[0] = 0;
    for (size_t b = 0; b < nb; ++b) {
        batch_tok_off[b] = tok_cur;
        batch_sl_off[b] = sl_cur;
        const PackedBatch *batch = &res->batches[b];
        for (size_t i = 0; i < batch->num_rows; ++i) {
            tok_cur += batch->row_lengths[i];
            sl_cur += batch->sl_counts[i];
            ++row_idx;
            out_val_offsets[row_idx] = tok_cur;
            out_sl_offsets[row_idx] = sl_cur;
        }
    }
    batch_tok_off[nb] = tok_cur;
    batch_sl_off[nb] = sl_cur;

    int32_t nt = num_threads < 1 ? 1 : (num_threads > (int32_t)nb ? (int32_t)nb : num_threads);
    if (res->total_tokens < 100000) nt = 1;
    PackMatCtx ctx = {res, batch_tok_off, batch_sl_off, out_sl_vals, out_col_bufs, nt};
    run_parallel(nt, pack_mat_worker, &ctx);
    free(batch_tok_off);
    free(batch_sl_off);
}

HALO_EXPORT void pack_result_destroy(void *r_ptr) {
    if (!r_ptr) return;
    PackedRunResult *res = (PackedRunResult *)r_ptr;
    for (size_t b = 0; b < res->num_batches; ++b) {
        PackedBatch *batch = &res->batches[b];
        free(batch->row_lengths);
        free(batch->sl_counts);
        free(batch->sl_vals);
        if (batch->col_bytes) {
            for (int32_t c = 0; c < res->num_cols; ++c) free(batch->col_bytes[c]);
            free(batch->col_bytes);
        }
        free(batch->col_byte_lens);
    }
    free(res->batches);
    free(res->elem_sizes);
    free(res);
}
