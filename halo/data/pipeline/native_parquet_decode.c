/* Dictionary & non-streaming Parquet string column chunk decoder (-O0). */
#include "native_parquet_internal.h"

bool pq_parse_dict_page(
    const uint8_t *file_data,
    const PageDesc *dict_desc,
    int compression,
    uint8_t **out_owned,
    const uint8_t ***out_ptrs,
    uint32_t **out_lens,
    uint32_t *out_count
) {
    const uint8_t *dsrc = file_data + dict_desc->data_offset;
    size_t dcomp = (size_t)dict_desc->comp_size;
    size_t duncomp = (size_t)dict_desc->uncomp_size;
    const uint8_t *draw = NULL;
    if (compression == PQ_COMP_UNCOMPRESSED) {
        if (dcomp != duncomp) return false;
        draw = dsrc;
    } else {
        uint8_t *owned = (uint8_t *)malloc(duncomp ? duncomp : 1);
        if (!owned || !pq_snappy_decompress(dsrc, dcomp, owned, duncomp)) {
            free(owned);
            return false;
        }
        *out_owned = owned;
        draw = owned;
    }
    uint32_t dcnt = (uint32_t)dict_desc->num_values;
    const uint8_t **ptrs = (const uint8_t **)malloc((dcnt ? dcnt : 1) * sizeof(uint8_t *));
    uint32_t *lens = (uint32_t *)malloc((dcnt ? dcnt : 1) * sizeof(uint32_t));
    if (!ptrs || !lens) {
        free(ptrs);
        free(lens);
        return false;
    }
    const uint8_t *p = draw;
    const uint8_t *pend = draw + duncomp;
    for (uint32_t i = 0; i < dcnt; ++i) {
        if ((size_t)(pend - p) < 4) { free(ptrs); free(lens); return false; }
        uint32_t slen = rd_le32(p);
        p += 4;
        if (slen > (size_t)(pend - p)) { free(ptrs); free(lens); return false; }
        ptrs[i] = p;
        lens[i] = slen;
        p += slen;
    }
    *out_ptrs = ptrs;
    *out_lens = lens;
    *out_count = dcnt;
    return true;
}

typedef struct {
    const uint8_t *file_data;
    int max_def_level;
    int compression;
    ParquetColResult *res;
    _Atomic int64_t next_page;
    _Atomic int failed;
} PqDecodeCtx;

static void pq_decode_worker(int32_t tid, void *arg) {
    (void)tid;
    PqDecodeCtx *ctx = (PqDecodeCtx *)arg;
    ParquetColResult *res = ctx->res;
    while (!atomic_load_explicit(&ctx->failed, memory_order_relaxed)) {
        int64_t pi = atomic_fetch_add_explicit(&ctx->next_page, 1, memory_order_relaxed);
        if (pi >= (int64_t)res->num_pages) break;
        DecodedPage *pg = &res->pages[pi];
        const uint8_t *src = ctx->file_data + pg->desc.data_offset;
        size_t comp_sz = (size_t)pg->desc.comp_size;
        size_t uncomp_sz = (size_t)pg->desc.uncomp_size;
        const uint8_t *raw = NULL;

        if (ctx->compression == PQ_COMP_UNCOMPRESSED) {
            if (comp_sz != uncomp_sz) { atomic_store(&ctx->failed, 1); return; }
            raw = src;
        } else {
            uint8_t *buf = res->page_slab + pg->slab_offset;
            if (!pq_snappy_decompress(src, comp_sz, buf, uncomp_sz)) {
                atomic_store(&ctx->failed, 1);
                return;
            }
            raw = buf;
        }

        size_t pos = 0;
        if (ctx->max_def_level == 1) {
            if (pos + 4 > uncomp_sz) { atomic_store(&ctx->failed, 1); return; }
            uint32_t def_len = rd_le32(raw + pos);
            pos += 4;
            if (def_len > uncomp_sz - pos) { atomic_store(&ctx->failed, 1); return; }
            if (!pq_decode_def_levels(raw + pos, def_len, pg->desc.num_values, &pg->valid, &pg->null_count)) {
                atomic_store(&ctx->failed, 1);
                return;
            }
            pos += def_len;
        }
        pg->non_null_count = pg->desc.num_values - pg->null_count;

        if (pg->desc.encoding == PQ_ENC_PLAIN) {
            pg->payload = raw + pos;
            pg->payload_len = uncomp_sz - pos;
            const uint8_t *p = pg->payload;
            const uint8_t *pend = p + pg->payload_len;
            int64_t tot = 0;
            for (int32_t i = 0; i < pg->non_null_count; ++i) {
                if ((size_t)(pend - p) < 4) { atomic_store(&ctx->failed, 1); return; }
                uint32_t slen = rd_le32(p);
                p += 4;
                if (slen > (size_t)(pend - p)) { atomic_store(&ctx->failed, 1); return; }
                tot += slen;
                p += slen;
            }
            pg->total_str_bytes = tot;
        } else if (pg->desc.encoding == PQ_ENC_RLE_DICT || pg->desc.encoding == PQ_ENC_PLAIN_DICT) {
            if (res->dict_count == 0 && pg->non_null_count > 0) { atomic_store(&ctx->failed, 1); return; }
            if (pg->non_null_count > 0) {
                if (pos >= uncomp_sz) { atomic_store(&ctx->failed, 1); return; }
                uint32_t bw = raw[pos++];
                uint32_t *idxs = (uint32_t *)malloc((size_t)pg->non_null_count * sizeof(uint32_t));
                if (!idxs || !pq_decode_rle_u32(raw + pos, uncomp_sz - pos, bw, pg->non_null_count, idxs, res->dict_count)) {
                    free(idxs);
                    atomic_store(&ctx->failed, 1);
                    return;
                }
                pg->dict_indices = idxs;
                int64_t tot = 0;
                for (int32_t i = 0; i < pg->non_null_count; ++i) tot += res->dict_lens[idxs[i]];
                pg->total_str_bytes = tot;
            }
        } else {
            atomic_store(&ctx->failed, 1);
            return;
        }
    }
}

HALO_EXPORT void pq_col_destroy(void *handle) {
    if (!handle) return;
    ParquetColResult *res = (ParquetColResult *)handle;
    for (size_t i = 0; i < res->num_pages; ++i) {
        free(res->pages[i].valid);
        free(res->pages[i].dict_indices);
    }
    free(res->pages);
    free(res->page_slab);
    free(res->dict_owned);
    free(res->dict_ptrs);
    free(res->dict_lens);
    free(res);
}

HALO_EXPORT void *parquet_decode_string_chunk(
    const uint8_t *file_data,
    size_t file_size,
    int64_t chunk_start,
    int64_t chunk_end,
    int64_t expected_values,
    int max_def_level,
    int compression,
    int32_t num_threads
) {
    if (!file_data || chunk_start < 0 || chunk_end < chunk_start || (size_t)chunk_end > file_size ||
        expected_values < 0 || (max_def_level != 0 && max_def_level != 1) ||
        (compression != PQ_COMP_UNCOMPRESSED && compression != PQ_COMP_SNAPPY)) {
        return NULL;
    }
    ParquetColResult *res = (ParquetColResult *)calloc(1, sizeof(ParquetColResult));
    if (!res) return NULL;

    size_t pos = (size_t)chunk_start;
    size_t end = (size_t)chunk_end;
    bool has_dict = false;
    PageDesc dict_desc;
    size_t cap = 64;
    res->pages = (DecodedPage *)calloc(cap, sizeof(DecodedPage));
    if (!res->pages) { pq_col_destroy(res); return NULL; }

    while (pos < end) {
        PageDesc desc;
        if (!pq_parse_page_header(file_data, end, &pos, &desc)) { pq_col_destroy(res); return NULL; }
        if ((size_t)desc.comp_size > end - pos) { pq_col_destroy(res); return NULL; }
        pos += (size_t)desc.comp_size;
        if (desc.page_type == PQ_PAGE_DICT) {
            if (has_dict || (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_PLAIN_DICT)) {
                pq_col_destroy(res);
                return NULL;
            }
            dict_desc = desc;
            has_dict = true;
        } else if (desc.page_type == PQ_PAGE_DATA) {
            if (max_def_level == 1 && desc.def_encoding != PQ_ENC_RLE) { pq_col_destroy(res); return NULL; }
            if (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_RLE_DICT &&
                desc.encoding != PQ_ENC_PLAIN_DICT) {
                pq_col_destroy(res);
                return NULL;
            }
            if (res->num_pages >= cap) {
                size_t ncap = cap * 2;
                DecodedPage *np = (DecodedPage *)realloc(res->pages, ncap * sizeof(DecodedPage));
                if (!np) { pq_col_destroy(res); return NULL; }
                memset(np + cap, 0, (ncap - cap) * sizeof(DecodedPage));
                res->pages = np;
                cap = ncap;
            }
            res->pages[res->num_pages++].desc = desc;
        } else {
            pq_col_destroy(res);
            return NULL;
        }
    }

    if (has_dict) {
        if (!pq_parse_dict_page(
                file_data, &dict_desc, compression,
                &res->dict_owned, &res->dict_ptrs, &res->dict_lens, &res->dict_count
            )) {
            pq_col_destroy(res);
            return NULL;
        }
    }

    int32_t nt = num_threads < 1 ? 1 : ((size_t)num_threads > res->num_pages ? (int32_t)res->num_pages : num_threads);
    if (res->num_pages > 0) {
        if (compression == PQ_COMP_SNAPPY) {
            size_t slab_total = 0;
            for (size_t i = 0; i < res->num_pages; ++i) {
                res->pages[i].slab_offset = slab_total;
                size_t sz = (size_t)res->pages[i].desc.uncomp_size;
                slab_total += (sz + 63u) & ~(size_t)63u;
            }
            res->page_slab_len = slab_total ? slab_total : 1;
            res->page_slab = (uint8_t *)malloc(res->page_slab_len);
            if (!res->page_slab) { pq_col_destroy(res); return NULL; }
            hint_hugepage(res->page_slab, res->page_slab_len);
        }
        PqDecodeCtx ctx = {file_data, max_def_level, compression, res, 0, 0};
        atomic_init(&ctx.next_page, 0);
        atomic_init(&ctx.failed, 0);
        run_parallel(nt, pq_decode_worker, &ctx);
        if (atomic_load(&ctx.failed) != 0) { pq_col_destroy(res); return NULL; }
    }

    int64_t rcur = 0, bcur = 0, ntot = 0;
    for (size_t i = 0; i < res->num_pages; ++i) {
        res->pages[i].row_start = rcur;
        res->pages[i].byte_start = bcur;
        rcur += res->pages[i].desc.num_values;
        bcur += res->pages[i].total_str_bytes;
        ntot += res->pages[i].null_count;
    }
    if (rcur != expected_values) { pq_col_destroy(res); return NULL; }
    res->num_values = rcur;
    res->total_bytes = bcur;
    res->total_nulls = ntot;
    return res;
}

HALO_EXPORT int64_t pq_col_num_values(void *h) { return ((ParquetColResult *)h)->num_values; }
HALO_EXPORT int64_t pq_col_total_bytes(void *h) { return ((ParquetColResult *)h)->total_bytes; }
HALO_EXPORT int64_t pq_col_null_count(void *h) { return ((ParquetColResult *)h)->total_nulls; }

typedef struct {
    ParquetColResult *res;
    void *out_offsets;
    int offsets_is_i64;
    uint8_t *out_data;
    _Atomic int64_t next_page;
} PqMatCtx;

static void pq_mat_worker(int32_t tid, void *arg) {
    (void)tid;
    PqMatCtx *ctx = (PqMatCtx *)arg;
    ParquetColResult *res = ctx->res;
    while (true) {
        int64_t pi = atomic_fetch_add_explicit(&ctx->next_page, 1, memory_order_relaxed);
        if (pi >= (int64_t)res->num_pages) break;
        DecodedPage *pg = &res->pages[pi];
        int64_t r0 = pg->row_start;
        int64_t bcur = pg->byte_start;
        int32_t nv = pg->desc.num_values;
        const uint8_t *valid = pg->valid;

        if (pg->desc.encoding == PQ_ENC_PLAIN) {
            const uint8_t *p = pg->payload;
            if (!ctx->offsets_is_i64) {
                int32_t *offs = (int32_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = (int32_t)bcur;
                    if (!valid || valid[i]) {
                        uint32_t slen = rd_le32(p);
                        p += 4;
                        if (slen) memcpy(ctx->out_data + bcur, p, slen);
                        p += slen;
                        bcur += slen;
                    }
                }
            } else {
                int64_t *offs = (int64_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = bcur;
                    if (!valid || valid[i]) {
                        uint32_t slen = rd_le32(p);
                        p += 4;
                        if (slen) memcpy(ctx->out_data + bcur, p, slen);
                        p += slen;
                        bcur += slen;
                    }
                }
            }
        } else {
            const uint32_t *idxs = pg->dict_indices;
            int32_t di = 0;
            if (!ctx->offsets_is_i64) {
                int32_t *offs = (int32_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = (int32_t)bcur;
                    if (!valid || valid[i]) {
                        uint32_t idx = idxs[di++];
                        uint32_t slen = res->dict_lens[idx];
                        if (slen) memcpy(ctx->out_data + bcur, res->dict_ptrs[idx], slen);
                        bcur += slen;
                    }
                }
            } else {
                int64_t *offs = (int64_t *)ctx->out_offsets;
                for (int32_t i = 0; i < nv; ++i) {
                    offs[r0 + i] = bcur;
                    if (!valid || valid[i]) {
                        uint32_t idx = idxs[di++];
                        uint32_t slen = res->dict_lens[idx];
                        if (slen) memcpy(ctx->out_data + bcur, res->dict_ptrs[idx], slen);
                        bcur += slen;
                    }
                }
            }
        }
        free(pg->dict_indices);
        pg->dict_indices = NULL;
    }
}

HALO_EXPORT void pq_col_materialize(
    void *handle,
    void *out_offsets,
    int offsets_is_i64,
    uint8_t *out_data,
    uint8_t *out_validity,
    int32_t num_threads
) {
    ParquetColResult *res = (ParquetColResult *)handle;
    hint_hugepage(out_data, (size_t)res->total_bytes);
    if (res->num_pages > 0) {
        int32_t nt = num_threads < 1 ? 1 : ((size_t)num_threads > res->num_pages ? (int32_t)res->num_pages : num_threads);
        PqMatCtx ctx = {res, out_offsets, offsets_is_i64, out_data, 0};
        atomic_init(&ctx.next_page, 0);
        run_parallel(nt, pq_mat_worker, &ctx);
    }
    if (offsets_is_i64) {
        ((int64_t *)out_offsets)[res->num_values] = res->total_bytes;
    } else {
        ((int32_t *)out_offsets)[res->num_values] = (int32_t)res->total_bytes;
    }
    if (out_validity && res->total_nulls > 0) {
        size_t nbytes = ((size_t)res->num_values + 7u) >> 3;
        memset(out_validity, 0xFF, nbytes);
        for (size_t pi = 0; pi < res->num_pages; ++pi) {
            DecodedPage *pg = &res->pages[pi];
            if (!pg->valid) continue;
            int64_t r0 = pg->row_start;
            int32_t nv = pg->desc.num_values;
            for (int32_t i = 0; i < nv; ++i) {
                if (!pg->valid[i]) {
                    size_t bit = (size_t)(r0 + i);
                    out_validity[bit >> 3] &= (uint8_t)~(1u << (bit & 7u));
                }
            }
        }
    }
}

