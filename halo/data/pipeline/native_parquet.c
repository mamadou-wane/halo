/* Parallel C11 Snappy/uncompressed Parquet string column chunk decoder. */
#define _GNU_SOURCE
#include "native_bpe_internal.h"
#if defined(__linux__)
#include <sys/mman.h>
#endif

#define PQ_COMP_UNCOMPRESSED 0
#define PQ_COMP_SNAPPY 1

#define PQ_PAGE_DATA 0
#define PQ_PAGE_DICT 2

#define PQ_ENC_PLAIN 0
#define PQ_ENC_PLAIN_DICT 2
#define PQ_ENC_RLE 3
#define PQ_ENC_RLE_DICT 8

static inline uint32_t rd_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* Read unsigned LEB128 varint (up to 64 bits). */
static inline bool rd_varint(const uint8_t *buf, size_t end, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    unsigned shift = 0;
    while (*pos < end && shift < 64) {
        uint8_t b = buf[(*pos)++];
        v |= (uint64_t)(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            *out = v;
            return true;
        }
        shift += 7;
    }
    return false;
}

static inline int64_t zigzag_i64(uint64_t n) {
    return (int64_t)((n >> 1) ^ (uint64_t)(-(int64_t)(n & 1u)));
}

static bool thrift_skip(const uint8_t *buf, size_t end, size_t *pos, uint8_t ftype, int depth) {
    if (depth > 16) return false;
    uint64_t v = 0;
    switch (ftype) {
        case 1:
        case 2:
            return true;
        case 3:
            if (*pos + 1 > end) return false;
            *pos += 1;
            return true;
        case 4:
        case 5:
        case 6:
            return rd_varint(buf, end, pos, &v);
        case 7:
            if (*pos + 8 > end) return false;
            *pos += 8;
            return true;
        case 8:
            if (!rd_varint(buf, end, pos, &v)) return false;
            if (v > end - *pos) return false;
            *pos += (size_t)v;
            return true;
        case 9:
        case 10: {
            if (*pos >= end) return false;
            uint8_t b = buf[(*pos)++];
            uint64_t sz = b >> 4;
            uint8_t et = b & 0x0Fu;
            if (sz == 15 && !rd_varint(buf, end, pos, &sz)) return false;
            for (uint64_t i = 0; i < sz; ++i) {
                if (!thrift_skip(buf, end, pos, et, depth + 1)) return false;
            }
            return true;
        }
        case 11: {
            uint64_t sz = 0;
            if (!rd_varint(buf, end, pos, &sz)) return false;
            if (sz == 0) return true;
            if (*pos >= end) return false;
            uint8_t kv = buf[(*pos)++];
            for (uint64_t i = 0; i < sz; ++i) {
                if (!thrift_skip(buf, end, pos, kv >> 4, depth + 1)) return false;
                if (!thrift_skip(buf, end, pos, kv & 0x0Fu, depth + 1)) return false;
            }
            return true;
        }
        case 12: {
            int64_t fid = 0;
            while (*pos < end) {
                uint8_t b = buf[(*pos)++];
                if (b == 0) return true;
                uint8_t delta = b >> 4;
                uint8_t t = b & 0x0Fu;
                if (delta == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    fid = zigzag_i64(v);
                } else {
                    fid += delta;
                }
                (void)fid;
                if (!thrift_skip(buf, end, pos, t, depth + 1)) return false;
            }
            return false;
        }
        default:
            return false;
    }
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    size_t data_offset;
} PageDesc;

static bool parse_page_header(const uint8_t *buf, size_t end, size_t *pos, PageDesc *out) {
    memset(out, 0, sizeof(*out));
    out->page_type = -1;
    out->encoding = -1;
    out->def_encoding = -1;
    int64_t fid = 0;
    uint64_t v = 0;
    while (*pos < end) {
        uint8_t b = buf[(*pos)++];
        if (b == 0) {
            out->data_offset = *pos;
            return out->page_type >= 0 && out->uncomp_size >= 0 && out->comp_size >= 0 && out->num_values >= 0;
        }
        uint8_t delta = b >> 4;
        uint8_t t = b & 0x0Fu;
        if (delta == 0) {
            if (!rd_varint(buf, end, pos, &v)) return false;
            fid = zigzag_i64(v);
        } else {
            fid += delta;
        }
        if ((fid == 1 || fid == 2 || fid == 3) && t == 5) {
            if (!rd_varint(buf, end, pos, &v)) return false;
            int64_t iv = zigzag_i64(v);
            if (iv < 0 || iv > INT32_MAX) return false;
            if (fid == 1) out->page_type = (int32_t)iv;
            else if (fid == 2) out->uncomp_size = (int32_t)iv;
            else out->comp_size = (int32_t)iv;
        } else if (fid == 5 && t == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = sb >> 4;
                uint8_t st = sb & 0x0Fu;
                if (sd == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    sfid = zigzag_i64(v);
                } else {
                    sfid += sd;
                }
                if ((sfid == 1 || sfid == 2 || sfid == 3) && st == 5) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    int64_t iv = zigzag_i64(v);
                    if (iv < 0 || iv > INT32_MAX) return false;
                    if (sfid == 1) out->num_values = (int32_t)iv;
                    else if (sfid == 2) out->encoding = (int32_t)iv;
                    else out->def_encoding = (int32_t)iv;
                } else {
                    if (!thrift_skip(buf, end, pos, st, 1)) return false;
                }
            }
        } else if (fid == 7 && t == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = sb >> 4;
                uint8_t st = sb & 0x0Fu;
                if (sd == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    sfid = zigzag_i64(v);
                } else {
                    sfid += sd;
                }
                if ((sfid == 1 || sfid == 2) && st == 5) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    int64_t iv = zigzag_i64(v);
                    if (iv < 0 || iv > INT32_MAX) return false;
                    if (sfid == 1) out->num_values = (int32_t)iv;
                    else out->encoding = (int32_t)iv;
                } else {
                    if (!thrift_skip(buf, end, pos, st, 1)) return false;
                }
            }
        } else {
            if (!thrift_skip(buf, end, pos, t, 1)) return false;
        }
    }
    return false;
}

/* Fast bounds-checked Snappy decompressor. */
static bool snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len) {
    size_t spos = 0;
    uint64_t ulen = 0;
    if (!rd_varint(src, src_len, &spos, &ulen) || ulen != dst_len) return false;
    const uint8_t *sp = src + spos;
    const uint8_t *send = src + src_len;
    uint8_t *dp = dst;
    uint8_t *dend = dst + dst_len;

    while (sp < send) {
        uint8_t tag = *sp++;
        uint8_t kind = tag & 3u;
        if (kind == 0) {
            size_t len = (size_t)(tag >> 2);
            if (len < 60) {
                ++len;
            } else {
                size_t extra = len - 59;
                if ((size_t)(send - sp) < extra) return false;
                len = 0;
                for (size_t k = 0; k < extra; ++k) len |= ((size_t)sp[k]) << (8u * k);
                sp += extra;
                ++len;
            }
            if ((size_t)(send - sp) < len || (size_t)(dend - dp) < len) return false;
            memcpy(dp, sp, len);
            sp += len;
            dp += len;
        } else {
            size_t len, off;
            if (kind == 1) {
                if (sp >= send) return false;
                len = (size_t)(((tag >> 2) & 7u) + 4u);
                off = (((size_t)(tag & 0xE0u)) << 3) | (size_t)(*sp++);
            } else if (kind == 2) {
                if ((size_t)(send - sp) < 2) return false;
                len = (size_t)((tag >> 2) + 1u);
                off = (size_t)sp[0] | ((size_t)sp[1] << 8);
                sp += 2;
            } else {
                if ((size_t)(send - sp) < 4) return false;
                len = (size_t)((tag >> 2) + 1u);
                off = (size_t)rd_le32(sp);
                sp += 4;
            }
            if (off == 0 || off > (size_t)(dp - dst) || (size_t)(dend - dp) < len) return false;
            if (off >= len) {
                memcpy(dp, dp - off, len);
                dp += len;
            } else if (off >= 8 && (size_t)(dend - dp) >= len + 8) {
                uint8_t *target = dp + len;
                while (dp < target) {
                    memcpy(dp, dp - off, 8);
                    dp += 8;
                }
                dp = target;
            } else {
                for (size_t k = 0; k < len; ++k) dp[k] = dp[k - off];
                dp += len;
            }
        }
    }
    return dp == dend;
}

/* Decode Parquet RLE/bit-packed hybrid stream of ``count`` unsigned values of ``bit_width`` bits (1..32). */
static bool decode_rle_u32(
    const uint8_t *buf, size_t len, uint32_t bit_width, int32_t count, uint32_t *out, uint32_t max_val
) {
    if (bit_width == 0) {
        if (count > 0 && max_val == 0) return false;
        memset(out, 0, (size_t)count * sizeof(uint32_t));
        return true;
    }
    if (bit_width > 32) return false;
    size_t pos = 0;
    int32_t produced = 0;
    uint32_t rle_bytes = (bit_width + 7u) >> 3;
    uint64_t mask = (bit_width == 32) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);

    while (produced < count) {
        uint64_t hdr = 0;
        if (!rd_varint(buf, len, &pos, &hdr)) return false;
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if (pos + rle_bytes > len) return false;
            uint32_t val = 0;
            for (uint32_t k = 0; k < rle_bytes; ++k) val |= ((uint32_t)buf[pos + k]) << (8u * k);
            pos += rle_bytes;
            if (val >= max_val) return false;
            int32_t take = (run > (uint64_t)(count - produced)) ? (count - produced) : (int32_t)run;
            for (int32_t i = 0; i < take; ++i) out[produced + i] = val;
            produced += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups > (len - pos) / bit_width) return false;
            size_t total_vals = (size_t)groups * 8u;
            size_t need = (size_t)(count - produced);
            size_t emit = total_vals < need ? total_vals : need;
            uint64_t bitbuf = 0;
            unsigned bits = 0;
            const uint8_t *p = buf + pos;
            const uint8_t *pend = p + (size_t)groups * bit_width;
            for (size_t i = 0; i < emit; ++i) {
                while (bits < bit_width && p < pend) {
                    bitbuf |= ((uint64_t)(*p++)) << bits;
                    bits += 8;
                }
                uint32_t val = (uint32_t)(bitbuf & mask);
                bitbuf >>= bit_width;
                bits -= bit_width;
                if (val >= max_val) return false;
                out[produced++] = val;
            }
            pos += (size_t)groups * bit_width;
        }
    }
    return true;
}

/* Decode bit-width-1 definition levels; fast-paths all-1s (0 nulls) without allocating a validity array. */
static bool decode_def_levels(
    const uint8_t *buf, size_t len, int32_t count, uint8_t **out_valid, int32_t *out_nulls
) {
    *out_valid = NULL;
    *out_nulls = 0;
    if (count == 0) return true;
    /* Common case: single all-ones RLE run. */
    size_t pos = 0;
    uint64_t hdr = 0;
    if (rd_varint(buf, len, &pos, &hdr) && (hdr & 1u) == 0 && (hdr >> 1) >= (uint64_t)count && pos < len &&
        buf[pos] == 1u) {
        return true;
    }
    uint8_t *valid = (uint8_t *)malloc((size_t)count);
    if (!valid) return false;
    pos = 0;
    int32_t produced = 0;
    int32_t nulls = 0;
    while (produced < count) {
        if (!rd_varint(buf, len, &pos, &hdr)) { free(valid); return false; }
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if (pos >= len) { free(valid); return false; }
            uint8_t v = buf[pos++];
            if (v > 1u) { free(valid); return false; }
            int32_t take = (run > (uint64_t)(count - produced)) ? (count - produced) : (int32_t)run;
            memset(valid + produced, v, (size_t)take);
            if (v == 0) nulls += take;
            produced += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups > len - pos) { free(valid); return false; }
            for (uint64_t g = 0; g < groups && produced < count; ++g) {
                uint8_t byte = buf[pos + g];
                int32_t rem = count - produced;
                int32_t lim = rem < 8 ? rem : 8;
                for (int32_t b = 0; b < lim; ++b) {
                    uint8_t bit = (byte >> b) & 1u;
                    valid[produced++] = bit;
                    nulls += (1 - bit);
                }
            }
            pos += (size_t)groups;
        }
    }
    if (nulls == 0) {
        free(valid);
        return true;
    }
    *out_valid = valid;
    *out_nulls = nulls;
    return true;
}

typedef struct {
    PageDesc desc;
    size_t slab_offset;       /* Byte offset inside res->page_slab when Snappy-compressed. */
    const uint8_t *payload;   /* Start of PLAIN string stream (when encoding == PLAIN). */
    size_t payload_len;
    uint8_t *valid;           /* Non-NULL only when null_count > 0 (1 byte per row). */
    uint32_t *dict_indices;   /* Non-NULL when dictionary-encoded. */
    int32_t null_count;
    int32_t non_null_count;
    int64_t total_str_bytes;
    int64_t row_start;
    int64_t byte_start;
} DecodedPage;

typedef struct {
    uint8_t *page_slab;       /* Single contiguous buffer holding all Snappy-decompressed pages. */
    size_t page_slab_len;
    uint8_t *dict_owned;
    const uint8_t **dict_ptrs;
    uint32_t *dict_lens;
    uint32_t dict_count;
    DecodedPage *pages;
    size_t num_pages;
    int64_t num_values;
    int64_t total_bytes;
    int64_t total_nulls;
} ParquetColResult;

static void hint_hugepage(void *ptr, size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && len >= (2u << 20)) {
        uintptr_t p = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
        uintptr_t end = (uintptr_t)ptr + len;
        if (end > p) madvise((void *)p, end - p, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)len;
#endif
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
            if (!snappy_decompress(src, comp_sz, buf, uncomp_sz)) {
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
            if (!decode_def_levels(raw + pos, def_len, pg->desc.num_values, &pg->valid, &pg->null_count)) {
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
                if (!idxs || !decode_rle_u32(raw + pos, uncomp_sz - pos, bw, pg->non_null_count, idxs, res->dict_count)) {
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

void pq_col_destroy(void *handle) {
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

void *parquet_decode_string_chunk(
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
        if (!parse_page_header(file_data, end, &pos, &desc)) { pq_col_destroy(res); return NULL; }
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
        const uint8_t *dsrc = file_data + dict_desc.data_offset;
        size_t dcomp = (size_t)dict_desc.comp_size;
        size_t duncomp = (size_t)dict_desc.uncomp_size;
        const uint8_t *draw = NULL;
        if (compression == PQ_COMP_UNCOMPRESSED) {
            if (dcomp != duncomp) { pq_col_destroy(res); return NULL; }
            draw = dsrc;
        } else {
            res->dict_owned = (uint8_t *)malloc(duncomp ? duncomp : 1);
            if (!res->dict_owned || !snappy_decompress(dsrc, dcomp, res->dict_owned, duncomp)) {
                pq_col_destroy(res);
                return NULL;
            }
            draw = res->dict_owned;
        }
        uint32_t dcnt = (uint32_t)dict_desc.num_values;
        res->dict_ptrs = (const uint8_t **)malloc((dcnt ? dcnt : 1) * sizeof(uint8_t *));
        res->dict_lens = (uint32_t *)malloc((dcnt ? dcnt : 1) * sizeof(uint32_t));
        if (!res->dict_ptrs || !res->dict_lens) { pq_col_destroy(res); return NULL; }
        const uint8_t *p = draw;
        const uint8_t *pend = draw + duncomp;
        for (uint32_t i = 0; i < dcnt; ++i) {
            if ((size_t)(pend - p) < 4) { pq_col_destroy(res); return NULL; }
            uint32_t slen = rd_le32(p);
            p += 4;
            if (slen > (size_t)(pend - p)) { pq_col_destroy(res); return NULL; }
            res->dict_ptrs[i] = p;
            res->dict_lens[i] = slen;
            p += slen;
        }
        res->dict_count = dcnt;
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

int64_t pq_col_num_values(void *h) { return ((ParquetColResult *)h)->num_values; }
int64_t pq_col_total_bytes(void *h) { return ((ParquetColResult *)h)->total_bytes; }
int64_t pq_col_null_count(void *h) { return ((ParquetColResult *)h)->total_nulls; }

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

void pq_col_materialize(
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
