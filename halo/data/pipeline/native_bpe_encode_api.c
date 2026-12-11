/* Exported C11 Arrow BPE encode & materialize API glue (-O0). */
#include "native_bpe_internal.h"

static void *bpe_encode_impl(
    const BpeModel *m,
    const ArrowStrChunk *in_chunks,
    int32_t num_in_chunks,
    int64_t total_rows,
    const int64_t *row_indices,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    TokenizeRunResult *res = (TokenizeRunResult *)calloc(1, sizeof(TokenizeRunResult));
    if (total_rows <= 0 || num_in_chunks <= 0) return res;

    int64_t chunk_size = (row_indices != NULL && total_rows < 2048) ? 8 : 256;
    int64_t num_chunks = (total_rows + chunk_size - 1) / chunk_size;
    int32_t nthreads = num_threads < 1 ? 1 : (num_threads > num_chunks ? (int32_t)num_chunks : num_threads);

    res->chunks = (TokChunk *)calloc((size_t)num_chunks, sizeof(TokChunk));
    res->num_chunks = (size_t)num_chunks;
    res->slabs = (I32Buf *)calloc((size_t)nthreads, sizeof(I32Buf));
    res->num_slabs = nthreads;
    res->all_lengths = (int32_t *)malloc((size_t)total_rows * sizeof(int32_t));

    int64_t total_bytes = 0;
    if (!row_indices) {
        for (int32_t c = 0; c < num_in_chunks; ++c) {
            const ArrowStrChunk *ic = &in_chunks[c];
            int64_t b0 = ic->offsets_is_i64 ? ((const int64_t *)ic->offsets_ptr)[ic->array_offset]
                                            : ((const int32_t *)ic->offsets_ptr)[ic->array_offset];
            int64_t b1 = ic->offsets_is_i64 ? ((const int64_t *)ic->offsets_ptr)[ic->num_rows + ic->array_offset]
                                            : ((const int32_t *)ic->offsets_ptr)[ic->num_rows + ic->array_offset];
            if (b1 > b0) total_bytes += (b1 - b0);
        }
    } else {
        total_bytes = total_rows * 256;
    }

    bool add_eos = (append_eos != 0 && eos_id >= 0);
    int32_t cap = (truncate != 0) ? (add_eos ? max_length - 1 : max_length) : -1;
    SpSharedFcSlot *sp_sfc = NULL;
    SpSharedLongSlot *sp_sflc = NULL;
    uint32_t sp_sfc_mask = 0;
    uint32_t sp_sflc_mask = 0;
    if (bpe_can_use_sp_fused(m) && total_rows >= 256) {
        sp_sfc = (SpSharedFcSlot *)calloc(SP_SFC_SLOTS, sizeof(SpSharedFcSlot));
        sp_sflc = (SpSharedLongSlot *)calloc(SP_SFLC_SLOTS, sizeof(SpSharedLongSlot));
        if (sp_sfc) {
            hint_hugepage(sp_sfc, SP_SFC_SLOTS * sizeof(SpSharedFcSlot));
            sp_sfc_mask = SP_SFC_SLOTS - 1u;
        }
        if (sp_sflc) {
            hint_hugepage(sp_sflc, SP_SFLC_SLOTS * sizeof(SpSharedLongSlot));
            sp_sflc_mask = SP_SFLC_SLOTS - 1u;
        }
    }

    EncodeCtx ctx = {
        m,
        in_chunks,
        num_in_chunks,
        total_rows,
        row_indices,
        cap,
        add_eos,
        eos_id,
        check_nfc != 0,
        chunk_size,
        num_chunks,
        total_bytes / nthreads,
        res->slabs,
        res->all_lengths,
        res->chunks,
        sp_sfc,
        sp_sflc,
        sp_sfc_mask,
        sp_sflc_mask,
        0,
    };
    atomic_init(&ctx.next_chunk, 0);
    run_parallel(nthreads, encode_worker_hot, &ctx);
    free(sp_sfc);
    free(sp_sflc);

    int64_t kept_rows = 0, native_toks = 0;
    for (size_t cid = 0; cid < res->num_chunks; ++cid) {
        TokChunk *c = &res->chunks[cid];
        native_toks += (int64_t)c->num_tokens;
        const int32_t *lens = res->all_lengths + c->start_row;
        for (size_t i = 0; i < c->num_rows; ++i) {
            if (lens[i] != -1) ++kept_rows;
        }
        for (size_t i = 0; i < c->fallbacks.len; ++i) {
            i64_push(&res->fallback_indices, c->fallbacks.data[i]);
            u8_push(&res->fallback_reasons, c->fallback_reasons.data[i]);
        }
    }
    res->num_docs = kept_rows;
    res->native_tokens = native_toks;
    return res;
}

HALO_EXPORT void *bpe_encode_arrow(
    void *handle,
    int64_t num_rows,
    const void *offsets_ptr,
    int offsets_is_i64,
    int64_t array_offset,
    const uint8_t *data_ptr,
    const uint8_t *validity_ptr,
    const int64_t *row_indices,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    ArrowStrChunk one = {0, num_rows, offsets_ptr, offsets_is_i64, array_offset, data_ptr, validity_ptr};
    return bpe_encode_impl(
        (const BpeModel *)handle,
        &one,
        1,
        num_rows,
        row_indices,
        max_length,
        truncate,
        append_eos,
        eos_id,
        check_nfc,
        num_threads
    );
}

HALO_EXPORT void *bpe_encode_arrow_chunks(
    void *handle,
    int32_t num_in_chunks,
    const int64_t *chunk_num_rows,
    const void *const *chunk_offsets_ptrs,
    const int32_t *chunk_offsets_is_i64,
    const int64_t *chunk_array_offsets,
    const uint8_t *const *chunk_data_ptrs,
    const uint8_t *const *chunk_validity_ptrs,
    int64_t total_rows_override,
    const int64_t *row_indices,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    if (num_in_chunks <= 0) return calloc(1, sizeof(TokenizeRunResult));
    ArrowStrChunk *chunks = (ArrowStrChunk *)malloc((size_t)num_in_chunks * sizeof(ArrowStrChunk));
    int64_t rcur = 0;
    for (int32_t i = 0; i < num_in_chunks; ++i) {
        chunks[i].row_start = rcur;
        chunks[i].num_rows = chunk_num_rows[i];
        chunks[i].offsets_ptr = chunk_offsets_ptrs[i];
        chunks[i].offsets_is_i64 = chunk_offsets_is_i64[i];
        chunks[i].array_offset = chunk_array_offsets[i];
        chunks[i].data_ptr = chunk_data_ptrs[i];
        chunks[i].validity_ptr = chunk_validity_ptrs[i];
        rcur += chunk_num_rows[i];
    }
    int64_t total_rows = row_indices ? total_rows_override : rcur;
    void *res = bpe_encode_impl(
        (const BpeModel *)handle,
        chunks,
        num_in_chunks,
        total_rows,
        row_indices,
        max_length,
        truncate,
        append_eos,
        eos_id,
        check_nfc,
        num_threads
    );
    free(chunks);
    return res;
}

HALO_EXPORT int64_t tok_result_num_docs(void *r) { return ((TokenizeRunResult *)r)->num_docs; }
HALO_EXPORT int64_t tok_result_total_tokens(void *r) { return ((TokenizeRunResult *)r)->native_tokens; }
HALO_EXPORT int64_t tok_result_num_fallbacks(void *r) { return (int64_t)((TokenizeRunResult *)r)->fallback_indices.len; }
HALO_EXPORT const int64_t *tok_result_fallbacks(void *r) { return ((TokenizeRunResult *)r)->fallback_indices.data; }
HALO_EXPORT const uint8_t *tok_result_fallback_reasons(void *r) { return ((TokenizeRunResult *)r)->fallback_reasons.data; }
HALO_EXPORT const int64_t *tok_result_fb_str_offs(void *r) { return ((TokenizeRunResult *)r)->fb_str_offs.data; }
HALO_EXPORT const uint8_t *tok_result_fb_str_bytes(void *r) { return ((TokenizeRunResult *)r)->fb_str_bytes.data; }
HALO_EXPORT int64_t tok_result_fb_str_len(void *r) { return (int64_t)((TokenizeRunResult *)r)->fb_str_bytes.len; }

typedef struct {
    const TokenizeRunResult *res;
    const int64_t *chunk_dst_off;
    const int64_t *chunk_fb_start;
    int64_t fb_count;
    const int64_t *fb_offsets;
    const int32_t *fb_values;
    int32_t *out_values;
    int32_t nthreads;
} TokMatCtx;

static void tok_mat_worker(int32_t tid, void *arg) {
    TokMatCtx *ctx = (TokMatCtx *)arg;
    const TokenizeRunResult *res = ctx->res;
    for (size_t cid = (size_t)tid; cid < res->num_chunks; cid += (size_t)ctx->nthreads) {
        const TokChunk *chunk = &res->chunks[cid];
        const int32_t *src = res->slabs[chunk->slab_id].data + chunk->slab_offset;
        int32_t *dst = ctx->out_values + ctx->chunk_dst_off[cid];
        if (ctx->chunk_fb_start[cid] == ctx->chunk_fb_start[cid + 1]) {
            if (chunk->num_tokens > 0) memcpy(dst, src, chunk->num_tokens * sizeof(int32_t));
        } else {
            const int32_t *lens = res->all_lengths + chunk->start_row;
            size_t src_pos = 0, pending = 0;
            int64_t k = ctx->chunk_fb_start[cid];
            for (size_t i = 0; i < chunk->num_rows; ++i) {
                int32_t l = lens[i];
                if (l == -1) continue;
                if (l == -2) {
                    if (pending > 0) {
                        memcpy(dst, src + src_pos, pending * sizeof(int32_t));
                        dst += pending;
                        src_pos += pending;
                        pending = 0;
                    }
                    int64_t f0 = (k < ctx->fb_count) ? ctx->fb_offsets[k] : 0;
                    int64_t f1 = (k < ctx->fb_count) ? ctx->fb_offsets[k + 1] : 0;
                    ++k;
                    if (f1 > f0) {
                        size_t n = (size_t)(f1 - f0);
                        memcpy(dst, ctx->fb_values + f0, n * sizeof(int32_t));
                        dst += n;
                    }
                } else if (l > 0) {
                    pending += (size_t)l;
                }
            }
            if (pending > 0) memcpy(dst, src + src_pos, pending * sizeof(int32_t));
        }
    }
}

HALO_EXPORT int64_t tok_result_materialize(
    void *r_ptr,
    int64_t fb_count,
    const int64_t *fb_offsets,
    const int32_t *fb_values,
    int64_t *out_offsets,
    int32_t *out_values,
    int32_t num_threads
) {
    const TokenizeRunResult *res = (const TokenizeRunResult *)r_ptr;
    size_t nc = res->num_chunks;
    int64_t *chunk_dst_off = (int64_t *)calloc(nc + 1, sizeof(int64_t));
    int64_t *chunk_fb_start = (int64_t *)calloc(nc + 1, sizeof(int64_t));

    int64_t out_row = 0, tok_cursor = 0, fb_k = 0;
    out_offsets[0] = 0;
    for (size_t cid = 0; cid < nc; ++cid) {
        chunk_dst_off[cid] = tok_cursor;
        chunk_fb_start[cid] = fb_k;
        const TokChunk *c = &res->chunks[cid];
        const int32_t *lens = res->all_lengths + c->start_row;
        for (size_t i = 0; i < c->num_rows; ++i) {
            int32_t l = lens[i];
            if (l == -1) continue;
            if (l == -2) {
                int64_t flen = (fb_k < fb_count) ? (fb_offsets[fb_k + 1] - fb_offsets[fb_k]) : 0;
                ++fb_k;
                if (flen <= 0) continue;
                tok_cursor += flen;
                out_offsets[++out_row] = tok_cursor;
            } else if (l > 0) {
                tok_cursor += l;
                out_offsets[++out_row] = tok_cursor;
            }
        }
    }
    chunk_dst_off[nc] = tok_cursor;
    chunk_fb_start[nc] = fb_k;

    if (out_values && tok_cursor > 0) hint_hugepage(out_values, (size_t)tok_cursor * sizeof(int32_t));
    int32_t nt = num_threads < 1 ? 1 : (num_threads > (int32_t)nc ? (int32_t)nc : num_threads);
    if (tok_cursor < 100000) nt = 1;
    TokMatCtx ctx = {res, chunk_dst_off, chunk_fb_start, fb_count, fb_offsets, fb_values, out_values, nt};
    run_parallel(nt, tok_mat_worker, &ctx);
    free(chunk_dst_off);
    free(chunk_fb_start);
    return out_row;
}

HALO_EXPORT void tok_result_destroy(void *r_ptr) {
    if (!r_ptr) return;
    TokenizeRunResult *res = (TokenizeRunResult *)r_ptr;
    for (int32_t t = 0; t < res->num_slabs; ++t) i32_free(&res->slabs[t]);
    free(res->slabs);
    free(res->all_lengths);
    for (size_t i = 0; i < res->num_chunks; ++i) {
        i64_free(&res->chunks[i].fallbacks);
        u8_free(&res->chunks[i].fallback_reasons);
    }
    free(res->chunks);
    i64_free(&res->fallback_indices);
    u8_free(&res->fallback_reasons);
    i64_free(&res->fb_str_offs);
    u8_free(&res->fb_str_bytes);
    free(res);
}
