/* Fused single-pass Parquet(text-only) -> L3-hot Snappy -> BPE slab encoder (-O1). */
#include "native_bpe_internal.h"
#include "native_parquet_internal.h"

typedef struct {
    uint8_t *owned;
    const uint8_t **ptrs;
    uint32_t *lens;
    uint32_t count;
} RgDict;

typedef struct {
    PageDesc desc;
    int32_t rg_idx;
    int32_t compression;
    int64_t row_start;
    I64Buf fb_str_offs;
    U8Buf fb_str_bytes;
} FusedPageMeta;

typedef struct {
    const BpeModel *m;
    const uint8_t *file_data;
    int max_def_level;
    const RgDict *rg_dicts;
    FusedPageMeta *pmeta;
    const size_t *page_order;
    size_t num_pages;
    int32_t cap;
    bool add_eos;
    int32_t eos_id;
    bool check_nfc;
    int64_t est_bytes_per_thread;
    TokenizeRunResult *res;
    SpSharedFcSlot *sp_sfc;
    SpSharedLongSlot *sp_sflc;
    uint32_t sp_sfc_mask;
    uint32_t sp_sflc_mask;
    _Atomic size_t next_page;
    _Atomic int failed;
} FusedPqBpeCtx;

static inline void fused_encode_one_doc(
    const FusedPqBpeCtx *ctx,
    int fused_kind,
    ThreadCaches *tc,
    SpThreadCaches *sc,
    I32Buf *slab,
    TokChunk *chunk,
    FusedPageMeta *pm,
    int64_t global_row,
    int32_t *out_len_slot,
    const uint8_t *str,
    size_t slen
) {
    if (slen == 0) {
        *out_len_slot = -1;
        return;
    }
    const BpeModel *m = ctx->m;
    size_t before = slab->len;

    if (__builtin_expect(fused_kind != 0, 1)) {
        if (__builtin_expect(before + slen + 2 > slab->cap, 0)) {
            i32_reserve(slab, before + slen + 2);
        }
        size_t doc_len = 0;
        int fb = (fused_kind == 1)
            ? bpe_encode_doc_cl100k_fused(m, str, slen, ctx->check_nfc, tc, slab->data + before, &doc_len)
            : bpe_encode_doc_sp_fused(m, str, slen, sc, slab->data + before, &doc_len);
        if (__builtin_expect(fb != 0, 0)) {
            *out_len_slot = -2;
            i64_push(&chunk->fallbacks, global_row);
            u8_push(&chunk->fallback_reasons, (uint8_t)fb);
            i64_push(&pm->fb_str_offs, (int64_t)pm->fb_str_bytes.len);
            u8_append(&pm->fb_str_bytes, str, slen);
            return;
        }
        if (ctx->cap >= 0 && doc_len > (size_t)ctx->cap) doc_len = (size_t)ctx->cap;
        if (ctx->add_eos) {
            slab->data[before + doc_len] = ctx->eos_id;
            ++doc_len;
        }
        slab->len = before + doc_len;
        *out_len_slot = (doc_len == 0) ? -1 : (int32_t)doc_len;
    } else {
        int fb = bpe_doc_needs_fallback(m, str, slen, ctx->check_nfc);
        if (fb != 0) {
            *out_len_slot = -2;
            i64_push(&chunk->fallbacks, global_row);
            u8_push(&chunk->fallback_reasons, (uint8_t)fb);
            i64_push(&pm->fb_str_offs, (int64_t)pm->fb_str_bytes.len);
            u8_append(&pm->fb_str_bytes, str, slen);
            return;
        }
        encode_doc_general(m, str, slen, tc->wc, slab, tc->hs);
        size_t doc_len = slab->len - before;
        if (ctx->cap >= 0 && doc_len > (size_t)ctx->cap) {
            doc_len = (size_t)ctx->cap;
            slab->len = before + doc_len;
        }
        if (ctx->add_eos) {
            i32_push(slab, ctx->eos_id);
            ++doc_len;
        }
        *out_len_slot = (doc_len == 0) ? -1 : (int32_t)doc_len;
    }
}

static void fused_pq_bpe_worker(int32_t tid, void *arg) {
    FusedPqBpeCtx *ctx = (FusedPqBpeCtx *)arg;
    const BpeModel *m = ctx->m;
    const bool use_cl100k_fused =
        m->regex_kind == REGEX_CL100K && m->is_byte_level &&
        (m->added_count == 0 || (m->single_added_byte >= 0 && ASCII_CLASS[(uint8_t)m->single_added_byte] == C_OTHER));
    const int fused_kind = use_cl100k_fused ? 1 : (bpe_can_use_sp_fused(m) ? 2 : 0);

    FastPieceSlot *fc = (fused_kind == 1) ? (FastPieceSlot *)calloc(FC_SLOTS, sizeof(FastPieceSlot)) : NULL;
    FastLongSlot *flc = (fused_kind == 1) ? (FastLongSlot *)calloc(FLC_SLOTS, sizeof(FastLongSlot)) : NULL;
    SpFastSlot *sp_fc = (fused_kind == 2) ? (SpFastSlot *)calloc(SP_FC_SLOTS, sizeof(SpFastSlot)) : NULL;
    SpLongSlot *sp_flc = (fused_kind == 2) ? (SpLongSlot *)calloc(SP_FLC_SLOTS, sizeof(SpLongSlot)) : NULL;
    WordCache wc;
    HeapScratch hs;
    if (fused_kind == 2) sp_wc_init(&wc);
    else hot_wc_init(&wc);
    hot_hs_init(&hs);
    ThreadCaches tc = {fc, flc, &wc, &hs};
    SpThreadCaches sc = {sp_fc, sp_flc, ctx->sp_sfc, ctx->sp_sflc, ctx->sp_sfc_mask, ctx->sp_sflc_mask, &wc, &hs};

    I32Buf *slab = &ctx->res->slabs[tid];
    size_t init_cap = (size_t)(ctx->est_bytes_per_thread / 3 + 4096);
    if (init_cap < 4096) init_cap = 4096;
    i32_reserve(slab, init_cap);
    hint_hugepage(slab->data, slab->cap * sizeof(int32_t));

    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;

    while (true) {
        if (atomic_load_explicit(&ctx->failed, memory_order_relaxed)) break;
        size_t wi = atomic_fetch_add_explicit(&ctx->next_page, 1, memory_order_relaxed);
        if (wi >= ctx->num_pages) break;
        size_t pi = ctx->page_order[wi];

        FusedPageMeta *pm = &ctx->pmeta[pi];
        TokChunk *chunk = &ctx->res->chunks[pi];
        int32_t nv = pm->desc.num_values;
        int64_t r0 = pm->row_start;
        chunk->slab_id = tid;
        chunk->slab_offset = slab->len;
        chunk->start_row = r0;
        chunk->num_rows = (size_t)nv;
        int32_t *lengths = ctx->res->all_lengths + r0;

        const uint8_t *src = ctx->file_data + pm->desc.data_offset;
        size_t comp_sz = (size_t)pm->desc.comp_size;
        size_t uncomp_sz = (size_t)pm->desc.uncomp_size;
        const uint8_t *raw = NULL;
        if (pm->compression == PQ_COMP_UNCOMPRESSED) {
            if (comp_sz != uncomp_sz) { atomic_store(&ctx->failed, 1); break; }
            raw = src;
        } else {
            if (uncomp_sz > scratch_cap) {
                size_t ncap = uncomp_sz ? uncomp_sz : 1;
                uint8_t *ns = (uint8_t *)realloc(scratch, ncap);
                if (!ns) { atomic_store(&ctx->failed, 1); break; }
                scratch = ns;
                scratch_cap = ncap;
            }
            if (!pq_snappy_decompress(src, comp_sz, scratch, uncomp_sz)) {
                atomic_store(&ctx->failed, 1);
                break;
            }
            raw = scratch;
        }

        size_t pos = 0;
        uint8_t *valid = NULL;
        int32_t null_cnt = 0;
        if (ctx->max_def_level == 1) {
            if (pos + 4 > uncomp_sz) { atomic_store(&ctx->failed, 1); break; }
            uint32_t def_len = rd_le32(raw + pos);
            pos += 4;
            if (def_len > uncomp_sz - pos || !pq_decode_def_levels(raw + pos, def_len, nv, &valid, &null_cnt)) {
                free(valid);
                atomic_store(&ctx->failed, 1);
                break;
            }
            pos += def_len;
        }

        if (pm->desc.encoding == PQ_ENC_PLAIN) {
            const uint8_t *p = raw + pos;
            const uint8_t *pend = raw + uncomp_sz;
            for (int32_t i = 0; i < nv; ++i) {
                if (valid && !valid[i]) {
                    lengths[i] = -1;
                    continue;
                }
                if (__builtin_expect((size_t)(pend - p) < 4, 0)) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                uint32_t slen = rd_le32(p);
                p += 4;
                if (__builtin_expect(slen > (size_t)(pend - p), 0)) {
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                const uint8_t *str = p;
                p += slen;
                fused_encode_one_doc(ctx, fused_kind, &tc, &sc, slab, chunk, pm, r0 + i, &lengths[i], str, slen);
            }
        } else {
            const RgDict *dict = &ctx->rg_dicts[pm->rg_idx];
            int32_t non_null = nv - null_cnt;
            if (non_null == 0) {
                for (int32_t i = 0; i < nv; ++i) lengths[i] = -1;
            } else {
                if (dict->count == 0 || pos >= uncomp_sz) {
                    free(valid);
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                uint32_t bw = raw[pos++];
                uint32_t *idxs = (uint32_t *)malloc((size_t)non_null * sizeof(uint32_t));
                if (!idxs || !pq_decode_rle_u32(raw + pos, uncomp_sz - pos, bw, non_null, idxs, dict->count)) {
                    free(idxs);
                    free(valid);
                    atomic_store(&ctx->failed, 1);
                    break;
                }
                int32_t di = 0;
                for (int32_t i = 0; i < nv; ++i) {
                    if (valid && !valid[i]) {
                        lengths[i] = -1;
                        continue;
                    }
                    uint32_t idx = idxs[di++];
                    fused_encode_one_doc(
                        ctx, fused_kind, &tc, &sc, slab, chunk, pm, r0 + i, &lengths[i], dict->ptrs[idx], dict->lens[idx]
                    );
                }
                free(idxs);
            }
        }
        free(valid);
        chunk->num_tokens = slab->len - chunk->slab_offset;
    }

    free(scratch);
    free(fc);
    free(flc);
    free(sp_fc);
    free(sp_flc);
    hot_wc_free(&wc);
    hot_hs_free(&hs);
}

static void free_rg_dicts(RgDict *dicts, int32_t n) {
    if (!dicts) return;
    for (int32_t i = 0; i < n; ++i) {
        free(dicts[i].owned);
        free(dicts[i].ptrs);
        free(dicts[i].lens);
    }
    free(dicts);
}

static void free_pmeta(FusedPageMeta *pm, size_t n) {
    if (!pm) return;
    for (size_t i = 0; i < n; ++i) {
        i64_free(&pm[i].fb_str_offs);
        u8_free(&pm[i].fb_str_bytes);
    }
    free(pm);
}

HALO_EXPORT void *parquet_fused_encode_text_column(
    void *model_handle,
    const uint8_t *file_data,
    size_t file_size,
    int32_t num_row_groups,
    const int64_t *rg_cstarts,
    const int64_t *rg_cends,
    const int64_t *rg_num_values,
    const int32_t *rg_comps,
    int max_def_level,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    if (!model_handle || !file_data || num_row_groups <= 0 || (max_def_level != 0 && max_def_level != 1)) {
        return NULL;
    }

    RgDict *rg_dicts = (RgDict *)calloc((size_t)num_row_groups, sizeof(RgDict));
    size_t pcap = 64;
    size_t num_pages = 0;
    FusedPageMeta *pmeta = (FusedPageMeta *)calloc(pcap, sizeof(FusedPageMeta));
    if (!rg_dicts || !pmeta) {
        free_rg_dicts(rg_dicts, num_row_groups);
        free(pmeta);
        return NULL;
    }

    int64_t total_rows = 0;
    int64_t total_uncomp = 0;
    for (int32_t rg = 0; rg < num_row_groups; ++rg) {
        int64_t cstart = rg_cstarts[rg];
        int64_t cend = rg_cends[rg];
        int32_t comp = rg_comps[rg];
        if (cstart < 0 || cend < cstart || (size_t)cend > file_size || rg_num_values[rg] <= 0 ||
            (comp != PQ_COMP_UNCOMPRESSED && comp != PQ_COMP_SNAPPY)) {
            free_pmeta(pmeta, num_pages);
            free_rg_dicts(rg_dicts, num_row_groups);
            return NULL;
        }
        size_t pos = (size_t)cstart;
        size_t end = (size_t)cend;
        bool has_dict = false;
        PageDesc dict_desc;
        int64_t rg_rows = 0;

        while (pos < end) {
            PageDesc desc;
            if (!pq_parse_page_header(file_data, end, &pos, &desc) || (size_t)desc.comp_size > end - pos) {
                free_pmeta(pmeta, num_pages);
                free_rg_dicts(rg_dicts, num_row_groups);
                return NULL;
            }
            pos += (size_t)desc.comp_size;
            if (desc.page_type == PQ_PAGE_DICT) {
                if (has_dict || (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_PLAIN_DICT)) {
                    free_pmeta(pmeta, num_pages);
                    free_rg_dicts(rg_dicts, num_row_groups);
                    return NULL;
                }
                dict_desc = desc;
                has_dict = true;
            } else if (desc.page_type == PQ_PAGE_DATA) {
                if (max_def_level == 1 && desc.def_encoding != PQ_ENC_RLE) {
                    free_pmeta(pmeta, num_pages);
                    free_rg_dicts(rg_dicts, num_row_groups);
                    return NULL;
                }
                if (desc.encoding != PQ_ENC_PLAIN && desc.encoding != PQ_ENC_RLE_DICT &&
                    desc.encoding != PQ_ENC_PLAIN_DICT) {
                    free_pmeta(pmeta, num_pages);
                    free_rg_dicts(rg_dicts, num_row_groups);
                    return NULL;
                }
                if (desc.encoding != PQ_ENC_PLAIN && !has_dict) {
                    free_pmeta(pmeta, num_pages);
                    free_rg_dicts(rg_dicts, num_row_groups);
                    return NULL;
                }
                if (num_pages >= pcap) {
                    size_t ncap = pcap * 2;
                    FusedPageMeta *np = (FusedPageMeta *)realloc(pmeta, ncap * sizeof(FusedPageMeta));
                    if (!np) {
                        free_pmeta(pmeta, num_pages);
                        free_rg_dicts(rg_dicts, num_row_groups);
                        return NULL;
                    }
                    memset(np + pcap, 0, (ncap - pcap) * sizeof(FusedPageMeta));
                    pmeta = np;
                    pcap = ncap;
                }
                pmeta[num_pages].desc = desc;
                pmeta[num_pages].rg_idx = rg;
                pmeta[num_pages].compression = comp;
                pmeta[num_pages].row_start = total_rows;
                ++num_pages;
                total_rows += desc.num_values;
                rg_rows += desc.num_values;
                total_uncomp += desc.uncomp_size;
            } else {
                free_pmeta(pmeta, num_pages);
                free_rg_dicts(rg_dicts, num_row_groups);
                return NULL;
            }
        }
        if (rg_rows != rg_num_values[rg]) {
            free_pmeta(pmeta, num_pages);
            free_rg_dicts(rg_dicts, num_row_groups);
            return NULL;
        }
        if (has_dict) {
            if (!pq_parse_dict_page(
                    file_data, &dict_desc, comp,
                    &rg_dicts[rg].owned, &rg_dicts[rg].ptrs, &rg_dicts[rg].lens, &rg_dicts[rg].count
                )) {
                free_pmeta(pmeta, num_pages);
                free_rg_dicts(rg_dicts, num_row_groups);
                return NULL;
            }
        }
    }

    if (total_rows <= 0 || num_pages == 0) {
        free_pmeta(pmeta, num_pages);
        free_rg_dicts(rg_dicts, num_row_groups);
        return NULL;
    }

    int32_t nthreads = num_threads < 1 ? 1 : ((size_t)num_threads > num_pages ? (int32_t)num_pages : num_threads);
    TokenizeRunResult *res = (TokenizeRunResult *)calloc(1, sizeof(TokenizeRunResult));
    res->chunks = (TokChunk *)calloc(num_pages, sizeof(TokChunk));
    res->num_chunks = num_pages;
    res->slabs = (I32Buf *)calloc((size_t)nthreads, sizeof(I32Buf));
    res->num_slabs = nthreads;
    res->all_lengths = (int32_t *)malloc((size_t)total_rows * sizeof(int32_t));

    bool add_eos = (append_eos != 0 && eos_id >= 0);
    int32_t cap = (truncate != 0) ? (add_eos ? max_length - 1 : max_length) : -1;
    if (truncate != 0 && cap < 0) cap = 0;

    /* LPT dispatch order (largest pages first) minimizes tail imbalance while keeping output strictly page-ordered. */
    size_t *page_order = (size_t *)malloc(num_pages * sizeof(size_t));
    for (size_t i = 0; i < num_pages; ++i) page_order[i] = i;
    for (size_t i = 1; i < num_pages; ++i) {
        size_t key_idx = page_order[i];
        int32_t key_sz = pmeta[key_idx].desc.uncomp_size;
        size_t j = i;
        while (j > 0 && pmeta[page_order[j - 1]].desc.uncomp_size < key_sz) {
            page_order[j] = page_order[j - 1];
            --j;
        }
        page_order[j] = key_idx;
    }

    const BpeModel *m_ptr = (const BpeModel *)model_handle;
    SpSharedFcSlot *sp_sfc = NULL;
    SpSharedLongSlot *sp_sflc = NULL;
    uint32_t sp_sfc_mask = 0;
    uint32_t sp_sflc_mask = 0;
    if (bpe_can_use_sp_fused(m_ptr) && total_rows >= 256) {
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

    FusedPqBpeCtx ctx = {
        m_ptr,
        file_data,
        max_def_level,
        rg_dicts,
        pmeta,
        page_order,
        num_pages,
        cap,
        add_eos,
        eos_id,
        check_nfc != 0,
        total_uncomp / nthreads,
        res,
        sp_sfc,
        sp_sflc,
        sp_sfc_mask,
        sp_sflc_mask,
        0,
        0,
    };
    atomic_init(&ctx.next_page, 0);
    atomic_init(&ctx.failed, 0);
    run_parallel(nthreads, fused_pq_bpe_worker, &ctx);

    free(sp_sfc);
    free(sp_sflc);

    free(page_order);
    free_rg_dicts(rg_dicts, num_row_groups);

    if (atomic_load(&ctx.failed) != 0) {
        free_pmeta(pmeta, num_pages);
        /* Free partial TokenizeRunResult. */
        for (int32_t t = 0; t < res->num_slabs; ++t) i32_free(&res->slabs[t]);
        free(res->slabs);
        free(res->all_lengths);
        for (size_t i = 0; i < res->num_chunks; ++i) {
            i64_free(&res->chunks[i].fallbacks);
            u8_free(&res->chunks[i].fallback_reasons);
        }
        free(res->chunks);
        free(res);
        return NULL;
    }

    /* Deterministic ordered aggregation across pages 0 .. num_pages - 1. */
    int64_t kept_rows = 0, native_toks = 0;
    for (size_t pi = 0; pi < num_pages; ++pi) {
        TokChunk *c = &res->chunks[pi];
        FusedPageMeta *pm = &pmeta[pi];
        native_toks += (int64_t)c->num_tokens;
        const int32_t *lens = res->all_lengths + c->start_row;
        for (size_t i = 0; i < c->num_rows; ++i) {
            if (lens[i] != -1) ++kept_rows;
        }
        size_t nfb_p = c->fallbacks.len;
        if (nfb_p > 0) {
            int64_t base_off = (int64_t)res->fb_str_bytes.len;
            for (size_t i = 0; i < nfb_p; ++i) {
                i64_push(&res->fallback_indices, c->fallbacks.data[i]);
                u8_push(&res->fallback_reasons, c->fallback_reasons.data[i]);
                i64_push(&res->fb_str_offs, base_off + pm->fb_str_offs.data[i]);
            }
            if (pm->fb_str_bytes.len > 0) {
                u8_append(&res->fb_str_bytes, pm->fb_str_bytes.data, pm->fb_str_bytes.len);
            }
        }
    }
    i64_push(&res->fb_str_offs, (int64_t)res->fb_str_bytes.len);
    free_pmeta(pmeta, num_pages);

    res->num_docs = kept_rows;
    res->native_tokens = native_toks;
    return res;
}
