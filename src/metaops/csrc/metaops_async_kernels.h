/* Decode only the small control kernels supported by the FIFO worker. */
static int metaops_dev_range_classify(const void *ptr, size_t len) {
    VAlloc *v;
    pthread_mutex_lock(&g_state_mu);
    int valid = alloc_validate_range_locked(ptr, len, &v) == 1;
    pthread_mutex_unlock(&g_state_mu);
    return valid;
}
/* --------------------------------------------------------------------------
 * Targeted control-tensor reduction semantics.
 *
 * Megatron-LM's distributed control flow depends on a few tiny reduction
 * kernels (e.g. torch.sum of an int64 object-size tensor, torch.any/all,
 * torch.max/min over size lists).  Data-path kernels remain no-ops; only
 * single-output contiguous reductions over small control tensors are
 * evaluated so control values are real.
 * -------------------------------------------------------------------------- */
typedef struct MetaOpsReduceConfig {
    int element_size_bytes;
    int num_inputs;
    int num_outputs;
    int step_input;
    int step_output;
    int ctas_per_output;
    int input_mult[3];
    int output_mult[2];
    int block_width;
    int block_height;
    int num_threads;
    unsigned char vectorize_input;
    unsigned char _pad[3];
    int output_vec_size;
} MetaOpsReduceConfig;
_Static_assert(sizeof(MetaOpsReduceConfig) == 64, "unexpected control reduction ABI");

enum {
    METAOPS_REDUCE_NONE = 0,
    METAOPS_REDUCE_SUM,
    METAOPS_REDUCE_OR,
    METAOPS_REDUCE_AND,
    METAOPS_REDUCE_MAX,
    METAOPS_REDUCE_MIN,
    METAOPS_REDUCE_PROD
};

static int metaops_parse_reduce_config(const char *nm, const unsigned char *p,
                                       MetaOpsReduceConfig *cfg, int *off) {
    // The registered ReduceOp carries an int64 identity before its config.
    // The compact form begins at the config. Never probe adjacent fields.
    *off = control_sum_signature(nm) ? offsetof(ControlSumLong, config) : 0;
    memcpy(cfg, p + *off, sizeof(*cfg));
    return cfg->element_size_bytes == 8 && cfg->num_inputs > 0 && cfg->num_outputs > 0 &&
           cfg->step_input > 0 && cfg->step_output > 0 && cfg->ctas_per_output == 1 &&
           cfg->block_width > 0 && cfg->block_width <= 1024 &&
           cfg->block_height > 0 && cfg->block_height <= 1024 &&
           cfg->num_threads == cfg->block_width * cfg->block_height && cfg->vectorize_input <= 1 &&
           (cfg->output_vec_size == 1 || cfg->output_vec_size == 2 ||
            cfg->output_vec_size == 4 || cfg->output_vec_size == 8);
}

static int metaops_reduce_op_kind(const char *nm) {
    if (!nm) return METAOPS_REDUCE_NONE;
    if (strstr(nm, "sum_functor") || strstr(nm, "sum_kernel_cuda")) return METAOPS_REDUCE_SUM;
    if (strstr(nm, "or_kernel_cuda")) return METAOPS_REDUCE_OR;
    if (strstr(nm, "and_kernel_cuda")) return METAOPS_REDUCE_AND;
    if (strstr(nm, "MaxNanFunctor") || strstr(nm, "max_kernel_cuda") || strstr(nm, "max_functor"))
        return METAOPS_REDUCE_MAX;
    if (strstr(nm, "MinNanFunctor") || strstr(nm, "min_kernel_cuda") || strstr(nm, "min_functor"))
        return METAOPS_REDUCE_MIN;
    if (strstr(nm, "prod_kernel_cuda") || strstr(nm, "prod_functor")) return METAOPS_REDUCE_PROD;
    return METAOPS_REDUCE_NONE;
}

static char metaops_reduce_scalar_type(const char *nm) {
    const char *p = strstr(nm, "8ReduceOpI");
    if (!p) return 0;
    return p[10];
}

static char metaops_reduce_out_type(const char *nm, char fallback) {
    size_t len = strlen(nm);
    size_t li1 = SIZE_MAX, li2 = SIZE_MAX;
    for (size_t i = 0; i + 1 < len; ++i) {
        if (nm[i] == 'L' && nm[i + 1] == 'i') {
            li2 = li1;
            li1 = i;
        }
    }
    if (li2 != SIZE_MAX && li2 >= 2) return nm[li2 - 1];
    return fallback;
}

static int metaops_mangled_type_size(char tc) {
    switch (tc) {
    case 'b':
    case 'a':
    case 'c':
        return 1;
    case 'h':
    case 's':
    case 't':
        return 2;
    case 'i':
    case 'j':
    case 'f':
        return 4;
    case 'l':
    case 'm':
    case 'x':
    case 'y':
    case 'd':
        return 8;
    default:
        return 0;
    }
}

static float metaops_fp16_to_float(uint16_t h);
static float metaops_bf16_to_float(uint16_t b);

typedef struct MetaOpsOffsetCalc {
    int dims;
    uint32_t sizes[25];
    uint32_t strides[25][2];
} MetaOpsOffsetCalc;

static int metaops_load_offset_calc(const unsigned char *p, int nargs, MetaOpsOffsetCalc *oc) {
    int dims = 0;
    memcpy(&dims, p, 4);
    if (dims < 0 || dims > 25) return 0;
    oc->dims = dims;
    for (int d = 0; d < dims; ++d) {
        uint32_t div = 0;
        memcpy(&div, p + 4 + (size_t)d * 12, 4);
        if (div == 0) return 0;
        oc->sizes[d] = div;
        for (int a = 0; a < nargs; ++a) {
            uint32_t st = 0;
            memcpy(&st, p + 304 + ((size_t)d * (size_t)nargs + (size_t)a) * 4, 4);
            oc->strides[d][a] = st;
        }
    }
    return 1;
}

static uint32_t metaops_offset_calc_get(const MetaOpsOffsetCalc *oc, uint32_t linear_idx, int arg) {
    uint32_t off = 0;
    for (int d = 0; d < oc->dims; ++d) {
        uint32_t mod = linear_idx % oc->sizes[d];
        linear_idx /= oc->sizes[d];
        off += mod * oc->strides[d][arg];
    }
    return off;
}

static int metaops_try_emulate_reduce_kernel(const char *nm, void **args) {
    if (!nm || !args || !args[0]) return 0;
    if (!strstr(nm, "reduce_kernel")) return 0;
    int op = metaops_reduce_op_kind(nm);
    if (op == METAOPS_REDUCE_NONE) return 0;
    const unsigned char *p = (const unsigned char *)args[0];
    MetaOpsReduceConfig cfg;
    int cfg_off = 0;
    if (!metaops_parse_reduce_config(nm, p, &cfg, &cfg_off)) return 0;
    if (cfg.num_outputs <= 0 || cfg.num_outputs > 4096) return 0;
    if (cfg.num_inputs <= 0 || cfg.num_inputs > 65536) return 0;
    if ((uint64_t)cfg.num_outputs * (uint64_t)cfg.num_inputs > 65536ULL) return 0;

    char stc = metaops_reduce_scalar_type(nm);
    char otc = metaops_reduce_out_type(nm, stc);
    int out_size = metaops_mangled_type_size(otc);
    if (out_size <= 0) out_size = cfg.element_size_bytes;
    int in_elem_size = metaops_mangled_type_size(stc);
    int is_half = 0, is_bf16 = 0;
    if (strstr(nm, "BFloat16") || strstr(nm, "bfloat16")) {
        is_bf16 = 1;
        in_elem_size = 2;
    } else if (strstr(nm, "Half") || strstr(nm, "__half")) {
        is_half = 1;
        in_elem_size = 2;
    }
    if (in_elem_size <= 0) in_elem_size = cfg.element_size_bytes;

    int is_float = (stc == 'f' || stc == 'd' || is_half || is_bf16 || cfg.element_size_bytes == 4 ||
                    cfg.element_size_bytes == 8) &&
                   !(stc == 'i' || stc == 'j' || stc == 'l' || stc == 'm' || stc == 'x' || stc == 'y' ||
                     stc == 's' || stc == 't');

    size_t in_bytes = (size_t)cfg.num_inputs * (size_t)in_elem_size;
    if (in_bytes == 0 || in_bytes > (1024ULL * 1024ULL)) return 0;

    /* The packed ABI stores both device pointers after two offset calculators. */

    size_t cfg_end = (size_t)cfg_off + sizeof(MetaOpsReduceConfig);
    size_t src_off = (cfg_end + 404 + 504 + 7) & ~(size_t)7;
    const void *src_ptr;
    void *dst_ptr;
    memcpy(&src_ptr, p + src_off, sizeof(src_ptr));
    memcpy(&dst_ptr, p + src_off + 8, sizeof(dst_ptr));
    if (!metaops_dev_range_classify(src_ptr, in_bytes) || !metaops_dev_range_classify(dst_ptr, out_size))
        return 0;
    unsigned char accum_byte = p[src_off + 56];
    unsigned char final_byte = p[src_off + 57];
    int noutputs = 0;
    memcpy(&noutputs, p + src_off + 60, sizeof(noutputs));
    if (final_byte != 1 || accum_byte != 0 || noutputs != 1) {
        return 0;
    }

    /* Decode the two OffsetCalculator objects that follow ReduceConfig. */
    size_t ic_off = cfg_end;
    size_t oc_off = ic_off + 404;
    if (oc_off + 504 > src_off) {
        if (src_off >= 504 + 404) {
            oc_off = src_off - 504;
            ic_off = oc_off - 404;
        } else {
            return 0;
        }
    }
    MetaOpsOffsetCalc ic, oc;
    if (!metaops_load_offset_calc(p + ic_off, 1, &ic) || !metaops_load_offset_calc(p + oc_off, 2, &oc)) {
        return 0;
    }

    int arg_size = cfg.element_size_bytes;
    if (arg_size != 1 && arg_size != 2 && arg_size != 4 && arg_size != 8) {
        return 0;
    }

    for (int o = 0; o < cfg.num_outputs; ++o) {
        uint32_t out_off = metaops_offset_calc_get(&oc, (uint32_t)o, 0);
        uint32_t in_base = metaops_offset_calc_get(&oc, (uint32_t)o, 1);
        if (!metaops_dev_range_classify((char *)dst_ptr + out_off, out_size)) return 0;

        if (is_bf16 && strstr(nm, "sum_functor") && otc == '_') {
            // BF16 gradient reduction with a substituted BF16 result type.
            if (metaops_apply_range((char *)dst_ptr + out_off, NULL, 2, -1)) return 0;
            continue;
        }
        if (is_float && metaops_control((const char *)src_ptr + in_base, in_elem_size, 0) == 0) {
            if (metaops_apply_range((char *)dst_ptr + out_off, NULL, out_size, -1)) return 0;
            continue;
        }
        int have = 0;
        double rf = 0.0;
        int64_t ri = 0;
        int bacc = (op == METAOPS_REDUCE_AND) ? 1 : 0;
        for (int i = 0; i < cfg.num_inputs; ++i) {
            uint32_t in_off = in_base + metaops_offset_calc_get(&ic, (uint32_t)i, 0);
            unsigned char raw[8] = {0};
            if (!metaops_dev_range_classify((const char *)src_ptr + in_off, in_elem_size) ||
                metaops_read_control(raw, (const char *)src_ptr + in_off, in_elem_size)) return 0;
            if (op == METAOPS_REDUCE_OR || op == METAOPS_REDUCE_AND) {
                int truth = 0;
                for (int k = 0; k < in_elem_size; ++k)
                    truth |= raw[k] != 0;
                if (op == METAOPS_REDUCE_OR)
                    bacc = bacc || truth;
                else
                    bacc = bacc && truth;
                ri = bacc ? 1 : 0;
                rf = (double)ri;
                have = 1;
                continue;
            }
            if (is_float) {
                double v = 0.0;
                if (is_half) {
                    uint16_t h;
                    memcpy(&h, raw, 2);
                    v = (double)metaops_fp16_to_float(h);
                } else if (is_bf16) {
                    uint16_t b;
                    memcpy(&b, raw, 2);
                    v = (double)metaops_bf16_to_float(b);
                } else if (in_elem_size == 4) {
                    float f;
                    memcpy(&f, raw, 4);
                    v = (double)f;
                } else if (in_elem_size == 8) {
                    double d;
                    memcpy(&d, raw, 8);
                    v = d;
                } else if (in_elem_size == 2) {
                    int16_t s;
                    memcpy(&s, raw, 2);
                    v = (double)s;
                } else {
                    v = (double)(int8_t)raw[0];
                }
                if (!have) {
                    if (op == METAOPS_REDUCE_PROD)
                        rf = 1.0;
                    else if (op == METAOPS_REDUCE_MAX || op == METAOPS_REDUCE_MIN)
                        rf = v;
                    else
                        rf = 0.0;
                    have = 1;
                }
                if (op == METAOPS_REDUCE_SUM)
                    rf += v;
                else if (op == METAOPS_REDUCE_PROD)
                    rf *= v;
                else if (op == METAOPS_REDUCE_MAX) {
                    if (isnan(v) || v > rf) rf = v;
                } else {
                    if (isnan(v) || v < rf) rf = v;
                }
            } else {
                int64_t v = 0;
                if (in_elem_size == 8) {
                    memcpy(&v, raw, 8);
                } else if (in_elem_size == 4) {
                    int32_t x;
                    memcpy(&x, raw, 4);
                    v = (int64_t)x;
                } else if (in_elem_size == 2) {
                    int16_t x;
                    memcpy(&x, raw, 2);
                    v = (int64_t)x;
                } else {
                    v = (int64_t)(int8_t)raw[0];
                }
                if (!have) {
                    if (op == METAOPS_REDUCE_PROD)
                        ri = 1;
                    else if (op == METAOPS_REDUCE_MAX || op == METAOPS_REDUCE_MIN)
                        ri = v;
                    else
                        ri = 0;
                    have = 1;
                }
                if (op == METAOPS_REDUCE_SUM)
                    ri += v;
                else if (op == METAOPS_REDUCE_PROD)
                    ri *= v;
                else if (op == METAOPS_REDUCE_MAX) {
                    if (v > ri) ri = v;
                } else {
                    if (v < ri) ri = v;
                }
            }
        }
        if (!have) continue;
        if (is_float) ri = (int64_t)rf;

        unsigned char out_buf[8] = {0};
        switch (otc) {
        case 'b':
        case 'a':
        case 'c':
            out_buf[0] = (ri != 0) ? 1 : 0;
            break;
        case 'f': {
            float f = (float)rf;
            memcpy(out_buf, &f, 4);
            break;
        }
        case 'd': {
            double d = rf;
            memcpy(out_buf, &d, 8);
            break;
        }
        case 'i':
        case 'j': {
            int32_t v = (int32_t)ri;
            memcpy(out_buf, &v, 4);
            break;
        }
        default: {
            int64_t v = ri;
            memcpy(out_buf, &v, 8);
            break;
        }
        }
        if (out_size > 8) out_size = 8;
        if (metaops_write_control((char *)dst_ptr + out_off, out_buf, out_size)) return 0;
    }
    return 1;
}
/* --------------------------------------------------------------------------
 * Targeted control-tensor elementwise semantics.
 *
 * Distributed checkpointing/object collectives perform scalar arithmetic on
 * small CUDA control tensors (sizes, offsets, comparisons).  Emulate the
 * handful of tiny pointwise kernels that carry control values; large
 * data-path kernels stay no-ops.
 * -------------------------------------------------------------------------- */
static int metaops_elem_type_size(char tc) {
    switch (tc) {
    case 'b':
    case 'a':
    case 'c':
    case 'h':
        return 1;
    case 's':
    case 't':
        return 2;
    case 'i':
    case 'j':
    case 'f':
        return 4;
    case 'l':
    case 'm':
    case 'x':
    case 'y':
    case 'd':
        return 8;
    default:
        return 0;
    }
}

static int metaops_elem_is_float(char tc) {
    return tc == 'f' || tc == 'd';
}

static int metaops_elem_read_val(const unsigned char *p, char tc, int64_t *iv, double *dv) {
    switch (tc) {
    case 'b':
        *iv = p[0] ? 1 : 0;
        *dv = (double)*iv;
        return 1;
    case 'a':
    case 'c':
        *iv = (int8_t)p[0];
        *dv = (double)*iv;
        return 1;
    case 'h':
        *iv = (uint8_t)p[0];
        *dv = (double)*iv;
        return 1;
    case 's': {
        int16_t v;
        memcpy(&v, p, 2);
        *iv = v;
        *dv = (double)v;
        return 1;
    }
    case 't': {
        uint16_t v;
        memcpy(&v, p, 2);
        *iv = (int64_t)v;
        *dv = (double)v;
        return 1;
    }
    case 'i': {
        int32_t v;
        memcpy(&v, p, 4);
        *iv = v;
        *dv = (double)v;
        return 1;
    }
    case 'j': {
        uint32_t v;
        memcpy(&v, p, 4);
        *iv = (int64_t)v;
        *dv = (double)v;
        return 1;
    }
    case 'l':
    case 'x': {
        int64_t v;
        memcpy(&v, p, 8);
        *iv = v;
        *dv = (double)v;
        return 1;
    }
    case 'm':
    case 'y': {
        uint64_t v;
        memcpy(&v, p, 8);
        *iv = (int64_t)v;
        *dv = (double)v;
        return 1;
    }
    case 'f': {
        float v;
        memcpy(&v, p, 4);
        *dv = v;
        *iv = (int64_t)v;
        return 1;
    }
    case 'd': {
        double v;
        memcpy(&v, p, 8);
        *dv = v;
        *iv = (int64_t)v;
        return 1;
    }
    default:
        return 0;
    }
}

static void metaops_elem_write_val(unsigned char *p, char tc, int64_t iv, double dv) {
    switch (tc) {
    case 'b':
        p[0] = (iv != 0) ? 1 : 0;
        break;
    case 'a':
    case 'c':
        p[0] = (uint8_t)(int8_t)iv;
        break;
    case 'h':
        p[0] = (uint8_t)iv;
        break;
    case 's': {
        int16_t v = (int16_t)iv;
        memcpy(p, &v, 2);
        break;
    }
    case 't': {
        uint16_t v = (uint16_t)iv;
        memcpy(p, &v, 2);
        break;
    }
    case 'i': {
        int32_t v = (int32_t)iv;
        memcpy(p, &v, 4);
        break;
    }
    case 'j': {
        uint32_t v = (uint32_t)iv;
        memcpy(p, &v, 4);
        break;
    }
    case 'l':
    case 'x': {
        int64_t v = iv;
        memcpy(p, &v, 8);
        break;
    }
    case 'm':
    case 'y': {
        uint64_t v = (uint64_t)iv;
        memcpy(p, &v, 8);
        break;
    }
    case 'f': {
        float v = (float)dv;
        memcpy(p, &v, 4);
        break;
    }
    case 'd': {
        double v = dv;
        memcpy(p, &v, 8);
        break;
    }
    default:
        break;
    }
}

static int metaops_elem_align(int v, int a) {
    if (a <= 1) return v;
    return ((v + a - 1) / a) * a;
}

static _Thread_local int ctrl_io_error, virtual_input;

static void metaops_elem_dev_read(void *dst, const void *src, size_t len) {
    if (!metaops_dev_range_classify(src, len) || metaops_read_control(dst, src, len)) {
        if (metaops_control(src, len, 0) == 0)
            virtual_input = 1;
        else
            ctrl_io_error = 1;
        memset(dst, 0, len);
    }
    return;
}
static void metaops_elem_dev_write(void *dst, const void *src, size_t len) {
    if (!metaops_dev_range_classify(dst, len)) {
        ctrl_io_error = 1;
        return;
    }
    if (virtual_input) {
        if (metaops_apply_range(dst, NULL, len, -1)) ctrl_io_error = 1;
        return;
    }
    if (ctrl_io_error || metaops_write_control(dst, src, len)) {
        ctrl_io_error = 1;
        metaops_apply_range(dst, NULL, len, -1);
    }
}

enum {
    METAOPS_ELEM_NONE = 0,
    METAOPS_ELEM_OR,
    METAOPS_ELEM_AND,
    METAOPS_ELEM_XOR,
    METAOPS_ELEM_ADD,
    METAOPS_ELEM_SUB,
    METAOPS_ELEM_MUL,
    METAOPS_ELEM_DIV,
    METAOPS_ELEM_MAX,
    METAOPS_ELEM_MIN,
    METAOPS_ELEM_EQ,
    METAOPS_ELEM_NE,
    METAOPS_ELEM_LT,
    METAOPS_ELEM_LE,
    METAOPS_ELEM_GT,
    METAOPS_ELEM_GE
};

static int metaops_elem_functor_kind(const char *nm) {
    if (strstr(nm, "BitwiseAndFunctorIb")) return METAOPS_ELEM_AND;
    if (strstr(nm, "BitwiseXorFunctorIb")) return METAOPS_ELEM_XOR;
    if (strstr(nm, "BitwiseOrFunctorIb")) return METAOPS_ELEM_OR;
    if (strstr(nm, "MulFunctor")) return METAOPS_ELEM_MUL;
    if (strstr(nm, "CompareEqFunctor")) return METAOPS_ELEM_EQ;
    if (strstr(nm, "CompareLtFunctor")) return METAOPS_ELEM_LT;
    if (strstr(nm, "CompareLeFunctor")) return METAOPS_ELEM_LE;
    if (strstr(nm, "CompareGtFunctor")) return METAOPS_ELEM_GT;
    if (strstr(nm, "CompareGeFunctor")) return METAOPS_ELEM_GE;
    if (strstr(nm, "AddFunctor")) return METAOPS_ELEM_ADD;
    if (strstr(nm, "SubFunctor")) return METAOPS_ELEM_SUB;
    if (strstr(nm, "DivFunctor")) return METAOPS_ELEM_DIV;
    if (strstr(nm, "MaximumFunctor")) return METAOPS_ELEM_MAX;
    if (strstr(nm, "MinimumFunctor")) return METAOPS_ELEM_MIN;
    if (strstr(nm, "div_floor_kernel_cuda")) return METAOPS_ELEM_DIV;
    return METAOPS_ELEM_NONE;
}

static int metaops_dtype_size(int dt, int *sz) {
    switch (dt) {
    case 0:
    case 1:
    case 11:
        *sz = 1;
        return 1;
    case 2:
    case 5:
    case 15:
    case 27:
        *sz = 2;
        return 1;
    case 3:
    case 6:
    case 28:
        *sz = 4;
        return 1;
    case 4:
    case 7:
    case 29:
        *sz = 8;
        return 1;
    default:
        return 0;
    }
}

static float metaops_fp16_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint16_t metaops_float_to_fp16(float val) {
    uint32_t f;
    memcpy(&f, &val, 4);
    uint16_t sign = (uint16_t)((f >> 16) & 0x8000u);
    uint32_t exp_bits = (f >> 23) & 0xffu;
    uint32_t mant = f & 0x7fffffu;
    if (exp_bits == 0xffu) {
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = (int32_t)exp_bits - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t mask = (1u << shift) - 1u;
        uint32_t rem = mant & mask;
        uint32_t half = 1u << (shift - 1u);
        uint32_t q = mant >> shift;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | (q & 0x3ffu));
    }
    uint32_t rem = mant & 0x1fffu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) {
            q = 0;
            e++;
        }
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (q & 0x3ffu));
}

static float metaops_bf16_to_float(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint16_t metaops_float_to_bf16(float val) {
    uint32_t f;
    memcpy(&f, &val, 4);
    if ((f & 0x7f800000u) == 0x7f800000u && (f & 0x007fffffu)) {
        return (uint16_t)((f >> 16) | 0x0040u);
    }
    uint32_t lsb = (f >> 16) & 1u;
    uint32_t rounded = f + 0x7fffu + lsb;
    return (uint16_t)(rounded >> 16);
}

typedef struct {
    int is_float;
    int64_t iv;
    double dv;
} MetaOpsScalarVal;

static int metaops_scalar_load(int dt, const unsigned char *p, MetaOpsScalarVal *v) {
    v->is_float = 0;
    v->iv = 0;
    v->dv = 0.0;
    switch (dt) {
    case 0:
        v->iv = p[0];
        v->dv = (double)v->iv;
        return 1;
    case 1:
        v->iv = (int8_t)p[0];
        v->dv = (double)v->iv;
        return 1;
    case 2: {
        int16_t x;
        memcpy(&x, p, 2);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 3: {
        int32_t x;
        memcpy(&x, p, 4);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 4: {
        int64_t x;
        memcpy(&x, p, 8);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 5: {
        uint16_t x;
        memcpy(&x, p, 2);
        float f = metaops_fp16_to_float(x);
        v->dv = f;
        v->iv = (int64_t)f;
        v->is_float = 1;
        return 1;
    }
    case 6: {
        float x;
        memcpy(&x, p, 4);
        v->dv = x;
        v->iv = (int64_t)x;
        v->is_float = 1;
        return 1;
    }
    case 7: {
        double x;
        memcpy(&x, p, 8);
        v->dv = x;
        v->iv = (int64_t)x;
        v->is_float = 1;
        return 1;
    }
    case 11:
        v->iv = p[0] ? 1 : 0;
        v->dv = (double)v->iv;
        return 1;
    case 15: {
        uint16_t x;
        memcpy(&x, p, 2);
        float f = metaops_bf16_to_float(x);
        v->dv = f;
        v->iv = (int64_t)f;
        v->is_float = 1;
        return 1;
    }
    case 27: {
        uint16_t x;
        memcpy(&x, p, 2);
        v->iv = x;
        v->dv = (double)x;
        return 1;
    }
    case 28: {
        uint32_t x;
        memcpy(&x, p, 4);
        v->iv = (int64_t)x;
        v->dv = (double)x;
        return 1;
    }
    case 29: {
        uint64_t x;
        memcpy(&x, p, 8);
        v->iv = (int64_t)x;
        v->dv = (double)x;
        return 1;
    }
    default:
        return 0;
    }
}

static int metaops_scalar_store(int dt, unsigned char *p, const MetaOpsScalarVal *v) {
    switch (dt) {
    case 0:
        p[0] = (uint8_t)v->iv;
        return 1;
    case 1:
        p[0] = (uint8_t)(int8_t)v->iv;
        return 1;
    case 2: {
        int16_t x = (int16_t)v->iv;
        memcpy(p, &x, 2);
        return 1;
    }
    case 3: {
        int32_t x = (int32_t)v->iv;
        memcpy(p, &x, 4);
        return 1;
    }
    case 4: {
        int64_t x = v->iv;
        memcpy(p, &x, 8);
        return 1;
    }
    case 5: {
        uint16_t x = metaops_float_to_fp16((float)v->dv);
        memcpy(p, &x, 2);
        return 1;
    }
    case 6: {
        float x = (float)v->dv;
        memcpy(p, &x, 4);
        return 1;
    }
    case 7: {
        double x = v->dv;
        memcpy(p, &x, 8);
        return 1;
    }
    case 11:
        p[0] = (v->is_float ? (v->dv != 0.0) : (v->iv != 0)) ? 1 : 0;
        return 1;
    case 15: {
        uint16_t x = metaops_float_to_bf16((float)v->dv);
        memcpy(p, &x, 2);
        return 1;
    }
    case 27: {
        uint16_t x = (uint16_t)v->iv;
        memcpy(p, &x, 2);
        return 1;
    }
    case 28: {
        uint32_t x = (uint32_t)v->iv;
        memcpy(p, &x, 4);
        return 1;
    }
    case 29: {
        uint64_t x = (uint64_t)v->iv;
        memcpy(p, &x, 8);
        return 1;
    }
    default:
        return 0;
    }
}

static int metaops_try_emulate_direct_copy(int N, void **args) {
    if (N <= 0 || !args[2] || !args[5] || !args[6]) return 0;
    const unsigned char *darr = (const unsigned char *)args[2];
    void *pout = NULL, *pin = NULL;
    memcpy(&pout, darr, sizeof(pout));
    memcpy(&pin, darr + 8, sizeof(pin));
    if (!pout || !pin) return 0;
    int in_dt = (int)(int8_t)((const unsigned char *)args[5])[0];
    int out_dt = (int)(int8_t)((const unsigned char *)args[6])[0];
    int in_sz = 0, out_sz = 0;
    if (!metaops_dtype_size(in_dt, &in_sz) || !metaops_dtype_size(out_dt, &out_sz)) return 0;
    uint32_t load_width, store_width;
    memcpy(&load_width, (const char *)args[5] + 4, 4);
    memcpy(&store_width, (const char *)args[6] + 4, 4);
    if (load_width != (unsigned)in_sz || store_width != (unsigned)out_sz ||
        !metaops_dev_range_classify(pin, (size_t)N * in_sz) ||
        !metaops_dev_range_classify(pout, (size_t)N * out_sz)) return 0;
    // Optimizer master weights often cast an already virtual bf16 tensor.
    // Preserve tensor provenance instead of reading synthetic control bytes.
    {
        int mode = metaops_control(pin, (size_t)N * in_sz, 0);
        if (mode == 0 || (mode == -2 && (size_t)N * in_sz > METAOPS_CTRL_MAX))
            return !metaops_apply_range(pout, NULL, (size_t)N * out_sz, -1);
    }
    int max_esz = in_sz > out_sz ? in_sz : out_sz;
    if ((uint64_t)N * (uint64_t)max_esz > (128ULL << 20)) return 0;
    const size_t chunk = 65536;
    unsigned char *ibuf = (unsigned char *)malloc(chunk * (size_t)in_sz);
    unsigned char *obuf = (unsigned char *)malloc(chunk * (size_t)out_sz);
    if (!ibuf || !obuf) {
        free(ibuf);
        free(obuf);
        return 0;
    }
    int rc = 1;
    for (int done = 0; done < N;) {
        int n = N - done;
        if ((size_t)n > chunk) n = (int)chunk;
        metaops_elem_dev_read(ibuf, (const unsigned char *)pin + (size_t)done * (size_t)in_sz,
                              (size_t)n * (size_t)in_sz);
        if (in_dt == out_dt) {
            memcpy(obuf, ibuf, (size_t)n * (size_t)in_sz);
        } else {
            for (int i = 0; i < n; ++i) {
                MetaOpsScalarVal v;
                if (!metaops_scalar_load(in_dt, ibuf + (size_t)i * (size_t)in_sz, &v) ||
                    !metaops_scalar_store(out_dt, obuf + (size_t)i * (size_t)out_sz, &v)) {
                    rc = 0;
                    break;
                }
            }
            if (!rc) break;
        }
        metaops_elem_dev_write((unsigned char *)pout + (size_t)done * (size_t)out_sz, obuf,
                               (size_t)n * (size_t)out_sz);
        done += n;
    }
    free(ibuf);
    free(obuf);
    return rc;
}

static int metaops_try_emulate_elementwise_kernel(const char *nm, void **args, int pointers) {
    if (!nm || !args || !args[0] || !args[1] || !args[2]) return 0;
    if (!strstr(nm, "vectorized_elementwise_kernel") &&
        !(strstr(nm, "unrolled_elementwise_kernel") && strstr(nm, "TrivialOffsetCalculator"))) {
        return 0;
    }
    int N = 0;
    memcpy(&N, args[0], sizeof(N));
    if (strstr(nm, "direct_copy_kernel_cuda") && strstr(nm, "unrolled_elementwise_kernel")) {
        return metaops_try_emulate_direct_copy(N, args);
    }
    if (N <= 0 || N > 65536) return 0;

    const unsigned char *f = (const unsigned char *)args[1];
    const unsigned char *darr = (const unsigned char *)args[2];
    void *p0 = NULL, *p1 = NULL, *p2 = NULL;
    memcpy(&p0, darr, sizeof(p0));
    if (pointers >= 2) memcpy(&p1, darr + 8, sizeof(p1));
    if (pointers >= 3) memcpy(&p2, darr + 16, sizeof(p2));
    if (!p0) return 0;

    char in_tc = 0, out_tc = 0, scalar_tc = 0;
    int op = METAOPS_ELEM_NONE;
    int other_side = 0;
    int scalar_off = 0;
    int compare_flag = -1;

    const char *on_self = strstr(nm, "CUDAFunctorOnSelf_add");
    const char *on_other = strstr(nm, "CUDAFunctorOnOther_add");
    const char *add_tt = strstr(nm, "CUDAFunctor_addI");
    const char *sub_tt = strstr(nm, "CUDAFunctor_subI");
    const char *au = strstr(nm, "AUnaryFunctorI");
    const char *bu = strstr(nm, "BUnaryFunctorI");
    const char *cs = strstr(nm, "compare_scalar_kernelI");

    if (on_self || on_other) {
        const char *base = on_self ? on_self : on_other;
        const char *tname = on_self ? "CUDAFunctorOnSelf_add" : "CUDAFunctorOnOther_add";
        in_tc = base[strlen(tname) + 1];
        out_tc = in_tc;
        scalar_tc = in_tc;
        int esz = metaops_elem_type_size(in_tc);
        if (esz <= 0) return 0;
        scalar_off = 0;
        op = METAOPS_ELEM_ADD;
        other_side = on_other ? 1 : 0;
        /* CUDAFunctorOnSelf_add/OnOther_add store {b, sign}: b is the
         * scalar operand and sign is +1 (add) or -1 (sub). */
        int64_t b_i = 0, s_i = 1;
        double b_d = 0.0, s_d = 1.0;
        if (!metaops_elem_read_val(f, scalar_tc, &b_i, &b_d)) return 0;
        if (!metaops_elem_read_val(f + esz, scalar_tc, &s_i, &s_d)) return 0;
        if (!(s_i == 1 || s_i == -1)) {
            s_i = 1;
            s_d = 1.0;
        }
        int in_sz = esz;
        size_t total_in = (size_t)N * (size_t)in_sz;
        if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
        unsigned char stack_in[4096], stack_out[4096];
        unsigned char *in_buf = total_in <= sizeof(stack_in) ? stack_in : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_in <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_in);
        if (!in_buf || !out_buf) {
            if (in_buf && in_buf != stack_in) free(in_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(in_buf, p1, total_in);
        for (int i = 0; i < N; ++i) {
            int64_t x_i = 0, r_i = 0;
            double x_d = 0.0, r_d = 0.0;
            metaops_elem_read_val(in_buf + (size_t)i * (size_t)in_sz, in_tc, &x_i, &x_d);
            if (metaops_elem_is_float(in_tc)) {
                r_d = other_side ? (b_d + s_d * x_d) : (x_d + b_d * s_d);
                r_i = (int64_t)r_d;
            } else {
                r_i = other_side ? (b_i + s_i * x_i) : (x_i + b_i * s_i);
                r_d = (double)r_i;
            }
            metaops_elem_write_val(out_buf + (size_t)i * (size_t)in_sz, out_tc, r_i, r_d);
        }
        metaops_elem_dev_write(p0, out_buf, total_in);
        if (in_buf != stack_in) free(in_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    if (add_tt || sub_tt) {
        const char *base = add_tt ? add_tt : sub_tt;
        const char *tname = add_tt ? "CUDAFunctor_addI" : "CUDAFunctor_subI";
        in_tc = base[strlen(tname)];
        out_tc = in_tc;
        scalar_tc = in_tc;
        int esz = metaops_elem_type_size(in_tc);
        if (esz <= 0 || !p2) return 0;
        op = sub_tt ? METAOPS_ELEM_SUB : METAOPS_ELEM_ADD;
        int64_t alpha_i;
        double alpha_d;
        if (!metaops_elem_read_val(f, scalar_tc, &alpha_i, &alpha_d)) return 0;
        size_t total_in = (size_t)N * (size_t)esz;
        if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
        unsigned char stack_a[4096], stack_b[4096], stack_out[4096];
        unsigned char *a_buf = total_in <= sizeof(stack_a) ? stack_a : (unsigned char *)malloc(total_in);
        unsigned char *b_buf = total_in <= sizeof(stack_b) ? stack_b : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_in <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_in);
        if (!a_buf || !b_buf || !out_buf) {
            if (a_buf && a_buf != stack_a) free(a_buf);
            if (b_buf && b_buf != stack_b) free(b_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(a_buf, p1, total_in);
        metaops_elem_dev_read(b_buf, p2, total_in);
        for (int i = 0; i < N; ++i) {
            int64_t a_i = 0, b_i = 0, r_i = 0;
            double a_d = 0.0, b_d = 0.0, r_d = 0.0;
            metaops_elem_read_val(a_buf + (size_t)i * (size_t)esz, in_tc, &a_i, &a_d);
            metaops_elem_read_val(b_buf + (size_t)i * (size_t)esz, in_tc, &b_i, &b_d);
            if (metaops_elem_is_float(in_tc)) {
                r_d = a_d + (sub_tt ? -alpha_d : alpha_d) * b_d;
                r_i = (int64_t)r_d;
            } else {
                uint64_t delta = (uint64_t)alpha_i * (uint64_t)b_i;
                r_i = (int64_t)((uint64_t)a_i + (sub_tt ? -delta : delta));
                r_d = (double)r_i;
            }
            metaops_elem_write_val(out_buf + (size_t)i * (size_t)esz, out_tc, r_i, r_d);
        }
        metaops_elem_dev_write(p0, out_buf, total_in);
        if (a_buf != stack_a) free(a_buf);
        if (b_buf != stack_b) free(b_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    if (au || bu) {
        const char *base = au ? au : bu;
        int prefix_len = au ? (int)strlen("AUnaryFunctorI") : (int)strlen("BUnaryFunctorI");
        in_tc = base[prefix_len];
        out_tc = base[prefix_len + 2];
        scalar_tc = base[prefix_len];
        int in_sz = metaops_elem_type_size(in_tc);
        int out_sz = metaops_elem_type_size(out_tc);
        if (in_sz <= 0 || out_sz <= 0) return 0;
        op = metaops_elem_functor_kind(nm);
        if (op == METAOPS_ELEM_NONE) return 0;
        scalar_off = metaops_elem_align(1, in_sz);
        int64_t sc_i = 0;
        double sc_d = 0.0;
        if (!metaops_elem_read_val(f + scalar_off, scalar_tc, &sc_i, &sc_d)) return 0;
        if (op == METAOPS_ELEM_EQ && f[0] != 0) op = METAOPS_ELEM_NE;
        size_t total_in = (size_t)N * (size_t)in_sz;
        size_t total_out = (size_t)N * (size_t)out_sz;
        if (total_in == 0 || total_out == 0 || total_in > (4ULL * 1024ULL * 1024ULL) ||
            total_out > (4ULL * 1024ULL * 1024ULL))
            return 0;
        unsigned char stack_in[4096], stack_out[4096];
        unsigned char *in_buf = total_in <= sizeof(stack_in) ? stack_in : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
        if (!in_buf || !out_buf) {
            if (in_buf && in_buf != stack_in) free(in_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(in_buf, p1, total_in);
        int in_float = metaops_elem_is_float(in_tc);
        for (int i = 0; i < N; ++i) {
            int64_t x_i = 0, r_i = 0;
            double x_d = 0.0, r_d = 0.0;
            metaops_elem_read_val(in_buf + (size_t)i * (size_t)in_sz, in_tc, &x_i, &x_d);
            // AUnary binds the first argument, BUnary binds the second.
            const double lhs_d = au ? sc_d : x_d, rhs_d = au ? x_d : sc_d;
            const int64_t lhs_i = au ? sc_i : x_i, rhs_i = au ? x_i : sc_i;
            if (in_float) {
                switch (op) {
                case METAOPS_ELEM_ADD:
                    r_d = lhs_d + rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_SUB:
                    r_d = lhs_d - rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_MUL:
                    r_d = lhs_d * rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_DIV:
                    r_d = lhs_d / rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_MAX:
                    r_d = lhs_d > rhs_d ? lhs_d : rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_MIN:
                    r_d = lhs_d < rhs_d ? lhs_d : rhs_d;
                    r_i = (int64_t)r_d;
                    break;
                case METAOPS_ELEM_EQ:
                    r_i = (lhs_d == rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_NE:
                    r_i = (lhs_d != rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_LT:
                    r_i = (lhs_d < rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_LE:
                    r_i = (lhs_d <= rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_GT:
                    r_i = (lhs_d > rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                case METAOPS_ELEM_GE:
                    r_i = (lhs_d >= rhs_d) ? 1 : 0;
                    r_d = (double)r_i;
                    break;
                default:
                    break;
                }
            } else {
                switch (op) {
                case METAOPS_ELEM_ADD:
                    r_i = lhs_i + rhs_i;
                    break;
                case METAOPS_ELEM_SUB:
                    r_i = lhs_i - rhs_i;
                    break;
                case METAOPS_ELEM_MUL:
                    r_i = lhs_i * rhs_i;
                    break;
                case METAOPS_ELEM_DIV: {
                    if (!rhs_i || (lhs_i == INT64_MIN && rhs_i == -1))
                        r_i = 0;
                    else {
                        int64_t q = lhs_i / rhs_i;
                        int64_t rem = lhs_i % rhs_i;
                        if (rem != 0 && ((rem < 0) != (rhs_i < 0))) q -= 1;
                        r_i = q;
                    }
                    break;
                }
                case METAOPS_ELEM_MAX:
                    r_i = lhs_i > rhs_i ? lhs_i : rhs_i;
                    break;
                case METAOPS_ELEM_MIN:
                    r_i = lhs_i < rhs_i ? lhs_i : rhs_i;
                    break;
                case METAOPS_ELEM_EQ:
                    r_i = (lhs_i == rhs_i);
                    break;
                case METAOPS_ELEM_NE:
                    r_i = (lhs_i != rhs_i);
                    break;
                case METAOPS_ELEM_LT:
                    r_i = (lhs_i < rhs_i);
                    break;
                case METAOPS_ELEM_LE:
                    r_i = (lhs_i <= rhs_i);
                    break;
                case METAOPS_ELEM_GT:
                    r_i = (lhs_i > rhs_i);
                    break;
                case METAOPS_ELEM_GE:
                    r_i = (lhs_i >= rhs_i);
                    break;
                default:
                    break;
                }
                if (op >= METAOPS_ELEM_EQ) r_i = r_i ? 1 : 0;
                r_d = (double)r_i;
            }
            metaops_elem_write_val(out_buf + (size_t)i * (size_t)out_sz, out_tc, r_i, r_d);
        }
        metaops_elem_dev_write(p0, out_buf, total_out);
        if (in_buf != stack_in) free(in_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    if (cs) {
        in_tc = cs[strlen("compare_scalar_kernelI")];
        out_tc = 'b';
        scalar_tc = in_tc;
        int in_sz = metaops_elem_type_size(in_tc);
        if (in_sz <= 0) return 0;
        int cmp_op = 0;
        memcpy(&cmp_op, f, sizeof(cmp_op));
        scalar_off = metaops_elem_align(4, in_sz);
        int64_t sc_i = 0;
        double sc_d = 0.0;
        if (!metaops_elem_read_val(f + scalar_off, scalar_tc, &sc_i, &sc_d)) return 0;
        if (cmp_op == 0)
            op = METAOPS_ELEM_GE;
        else if (cmp_op == 1)
            op = METAOPS_ELEM_GT;
        else if (cmp_op == 2)
            op = METAOPS_ELEM_LE;
        else if (cmp_op == 3)
            op = METAOPS_ELEM_LT;
        else if (cmp_op == 4)
            op = METAOPS_ELEM_EQ;
        else if (cmp_op == 5)
            op = METAOPS_ELEM_NE;
        else
            return 0;
        size_t total_in = (size_t)N * (size_t)in_sz;
        size_t total_out = (size_t)N;
        if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
        unsigned char stack_in[4096], stack_out[4096];
        unsigned char *in_buf = total_in <= sizeof(stack_in) ? stack_in : (unsigned char *)malloc(total_in);
        unsigned char *out_buf =
            total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
        if (!in_buf || !out_buf) {
            if (in_buf && in_buf != stack_in) free(in_buf);
            if (out_buf && out_buf != stack_out) free(out_buf);
            return 0;
        }
        metaops_elem_dev_read(in_buf, p1, total_in);
        int in_float = metaops_elem_is_float(in_tc);
        for (int i = 0; i < N; ++i) {
            int64_t x_i = 0;
            double x_d = 0.0;
            metaops_elem_read_val(in_buf + (size_t)i * (size_t)in_sz, in_tc, &x_i, &x_d);
            int cmp = 0;
            if (in_float) {
                if (op == METAOPS_ELEM_GE)
                    cmp = (x_d >= sc_d);
                else if (op == METAOPS_ELEM_GT)
                    cmp = (x_d > sc_d);
                else if (op == METAOPS_ELEM_LE)
                    cmp = (x_d <= sc_d);
                else if (op == METAOPS_ELEM_LT)
                    cmp = (x_d < sc_d);
                else if (op == METAOPS_ELEM_EQ)
                    cmp = (x_d == sc_d);
                else if (op == METAOPS_ELEM_NE)
                    cmp = (x_d != sc_d);
            } else {
                if (op == METAOPS_ELEM_GE)
                    cmp = (x_i >= sc_i);
                else if (op == METAOPS_ELEM_GT)
                    cmp = (x_i > sc_i);
                else if (op == METAOPS_ELEM_LE)
                    cmp = (x_i <= sc_i);
                else if (op == METAOPS_ELEM_LT)
                    cmp = (x_i < sc_i);
                else if (op == METAOPS_ELEM_EQ)
                    cmp = (x_i == sc_i);
                else if (op == METAOPS_ELEM_NE)
                    cmp = (x_i != sc_i);
            }
            out_buf[i] = cmp ? 1 : 0;
        }
        metaops_elem_dev_write(p0, out_buf, total_out);
        if (in_buf != stack_in) free(in_buf);
        if (out_buf != stack_out) free(out_buf);
        return 1;
    }

    {
        const char *cmp = strstr(nm, "CompareFunctorI");
        if (cmp) {
            in_tc = cmp[strlen("CompareFunctorI")];
            out_tc = 'b';
            int in_sz = metaops_elem_type_size(in_tc);
            if (in_sz <= 0 || !p1 || !p2) return 0;
            int cmp_op = 0;
            memcpy(&cmp_op, f, sizeof(cmp_op));
            if (cmp_op == 0)
                op = METAOPS_ELEM_GE;
            else if (cmp_op == 1)
                op = METAOPS_ELEM_GT;
            else if (cmp_op == 2)
                op = METAOPS_ELEM_LE;
            else if (cmp_op == 3)
                op = METAOPS_ELEM_LT;
            else
                return 0;
            size_t total_in = (size_t)N * (size_t)in_sz;
            size_t total_out = (size_t)N;
            if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL)) return 0;
            unsigned char stack_a[4096], stack_b[4096], stack_out[4096];
            unsigned char *a_buf = total_in <= sizeof(stack_a) ? stack_a : (unsigned char *)malloc(total_in);
            unsigned char *b_buf = total_in <= sizeof(stack_b) ? stack_b : (unsigned char *)malloc(total_in);
            unsigned char *out_buf =
                total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
            if (!a_buf || !b_buf || !out_buf) {
                if (a_buf && a_buf != stack_a) free(a_buf);
                if (b_buf && b_buf != stack_b) free(b_buf);
                if (out_buf && out_buf != stack_out) free(out_buf);
                return 0;
            }
            metaops_elem_dev_read(a_buf, p1, total_in);
            metaops_elem_dev_read(b_buf, p2, total_in);
            int in_float = metaops_elem_is_float(in_tc);
            for (int i = 0; i < N; ++i) {
                int64_t a_i = 0, b_i = 0;
                double a_d = 0.0, b_d = 0.0;
                metaops_elem_read_val(a_buf + (size_t)i * (size_t)in_sz, in_tc, &a_i, &a_d);
                metaops_elem_read_val(b_buf + (size_t)i * (size_t)in_sz, in_tc, &b_i, &b_d);
                int r = 0;
                if (in_float) {
                    if (op == METAOPS_ELEM_GE)
                        r = (a_d >= b_d);
                    else if (op == METAOPS_ELEM_GT)
                        r = (a_d > b_d);
                    else if (op == METAOPS_ELEM_LE)
                        r = (a_d <= b_d);
                    else if (op == METAOPS_ELEM_LT)
                        r = (a_d < b_d);
                } else {
                    if (op == METAOPS_ELEM_GE)
                        r = (a_i >= b_i);
                    else if (op == METAOPS_ELEM_GT)
                        r = (a_i > b_i);
                    else if (op == METAOPS_ELEM_LE)
                        r = (a_i <= b_i);
                    else if (op == METAOPS_ELEM_LT)
                        r = (a_i < b_i);
                }
                out_buf[i] = r ? 1 : 0;
            }
            metaops_elem_dev_write(p0, out_buf, total_out);
            if (a_buf != stack_a) free(a_buf);
            if (b_buf != stack_b) free(b_buf);
            if (out_buf != stack_out) free(out_buf);
            return 1;
        }
    }

    {
        const char *bf = strstr(nm, "BinaryFunctorI");
        if (bf) {
            const char *tp = bf + strlen("BinaryFunctorI");
            in_tc = tp[0];
            char in2_tc = tp[1];
            out_tc = tp[2];
            int in_sz = metaops_elem_type_size(in_tc);
            int in2_sz = metaops_elem_type_size(in2_tc);
            int out_sz = metaops_elem_type_size(out_tc);
            if (in_sz <= 0 || in2_sz != in_sz || out_sz <= 0 || !p1 || !p2) return 0;
            op = metaops_elem_functor_kind(nm);
            if (op == METAOPS_ELEM_NONE) return 0;
            if (op == METAOPS_ELEM_EQ && f[0] != 0) op = METAOPS_ELEM_NE;
            size_t total_in = (size_t)N * (size_t)in_sz;
            size_t total_out = (size_t)N * (size_t)out_sz;
            if (total_in == 0 || total_in > (4ULL * 1024ULL * 1024ULL) ||
                total_out > (4ULL * 1024ULL * 1024ULL))
                return 0;
            unsigned char stack_a[4096], stack_b[4096], stack_out[4096];
            unsigned char *a_buf = total_in <= sizeof(stack_a) ? stack_a : (unsigned char *)malloc(total_in);
            unsigned char *b_buf = total_in <= sizeof(stack_b) ? stack_b : (unsigned char *)malloc(total_in);
            unsigned char *out_buf =
                total_out <= sizeof(stack_out) ? stack_out : (unsigned char *)malloc(total_out);
            if (!a_buf || !b_buf || !out_buf) {
                if (a_buf && a_buf != stack_a) free(a_buf);
                if (b_buf && b_buf != stack_b) free(b_buf);
                if (out_buf && out_buf != stack_out) free(out_buf);
                return 0;
            }
            metaops_elem_dev_read(a_buf, p1, total_in);
            metaops_elem_dev_read(b_buf, p2, total_in);
            int in_float = metaops_elem_is_float(in_tc);
            for (int i = 0; i < N; ++i) {
                int64_t a_i = 0, b_i = 0, r_i = 0;
                double a_d = 0.0, b_d = 0.0, r_d = 0.0;
                metaops_elem_read_val(a_buf + (size_t)i * (size_t)in_sz, in_tc, &a_i, &a_d);
                metaops_elem_read_val(b_buf + (size_t)i * (size_t)in_sz, in2_tc, &b_i, &b_d);
                if (in_float) {
                    switch (op) {
                    case METAOPS_ELEM_ADD:
                        r_d = a_d + b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_SUB:
                        r_d = a_d - b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_MUL:
                        r_d = a_d * b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_DIV:
                        r_d = a_d / b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_MAX:
                        r_d = a_d > b_d ? a_d : b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_MIN:
                        r_d = a_d < b_d ? a_d : b_d;
                        r_i = (int64_t)r_d;
                        break;
                    case METAOPS_ELEM_EQ:
                        r_i = (a_d == b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_NE:
                        r_i = (a_d != b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_LT:
                        r_i = (a_d < b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_LE:
                        r_i = (a_d <= b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_GT:
                        r_i = (a_d > b_d);
                        r_d = (double)r_i;
                        break;
                    case METAOPS_ELEM_GE:
                        r_i = (a_d >= b_d);
                        r_d = (double)r_i;
                        break;
                    default:
                        break;
                    }
                } else {
                    switch (op) {
                    case METAOPS_ELEM_ADD:
                        r_i = a_i + b_i;
                        break;
                    case METAOPS_ELEM_SUB:
                        r_i = a_i - b_i;
                        break;
                    case METAOPS_ELEM_AND:
                        r_i = a_i & b_i;
                        break;
                    case METAOPS_ELEM_XOR:
                        r_i = a_i ^ b_i;
                        break;
                    case METAOPS_ELEM_OR:
                        r_i = a_i | b_i;
                        break;
                    case METAOPS_ELEM_MUL:
                        r_i = a_i * b_i;
                        break;
                    case METAOPS_ELEM_DIV:
                        r_i = (b_i == 0) ? 0 : (a_i / b_i);
                        break;
                    case METAOPS_ELEM_MAX:
                        r_i = a_i > b_i ? a_i : b_i;
                        break;
                    case METAOPS_ELEM_MIN:
                        r_i = a_i < b_i ? a_i : b_i;
                        break;
                    case METAOPS_ELEM_EQ:
                        r_i = (a_i == b_i);
                        break;
                    case METAOPS_ELEM_NE:
                        r_i = (a_i != b_i);
                        break;
                    case METAOPS_ELEM_LT:
                        r_i = (a_i < b_i);
                        break;
                    case METAOPS_ELEM_LE:
                        r_i = (a_i <= b_i);
                        break;
                    case METAOPS_ELEM_GT:
                        r_i = (a_i > b_i);
                        break;
                    case METAOPS_ELEM_GE:
                        r_i = (a_i >= b_i);
                        break;
                    default:
                        break;
                    }
                    if (op >= METAOPS_ELEM_EQ) r_i = r_i ? 1 : 0;
                    r_d = (double)r_i;
                }
                metaops_elem_write_val(out_buf + (size_t)i * (size_t)out_sz, out_tc, r_i, r_d);
            }
            metaops_elem_dev_write(p0, out_buf, total_out);
            if (a_buf != stack_a) free(a_buf);
            if (b_buf != stack_b) free(b_buf);
            if (out_buf != stack_out) free(out_buf);
            return 1;
        }
    }

    {
        const char *fill = strstr(nm, "FillFunctorI");
        if (fill) {
            in_tc = fill[strlen("FillFunctorI")];
            out_tc = in_tc;
            int esz = metaops_elem_type_size(in_tc);
            if (esz <= 0) return 0;
            int64_t v_i = 0;
            double v_d = 0.0;
            if (!metaops_elem_read_val(f, in_tc, &v_i, &v_d)) return 0;
            size_t total = (size_t)N * (size_t)esz;
            if (total == 0 || total > (4ULL * 1024ULL * 1024ULL)) return 0;
            unsigned char stack_out[4096] = {0};
            unsigned char *out_buf =
                total <= sizeof(stack_out) ? stack_out : (unsigned char *)calloc(total, 1);
            if (!out_buf) return 0;
            for (int i = 0; i < N; ++i) {
                metaops_elem_write_val(out_buf + (size_t)i * (size_t)esz, out_tc, v_i, v_d);
            }
            metaops_elem_dev_write(p0, out_buf, total);
            if (out_buf != stack_out) free(out_buf);
            return 1;
        }
    }

    (void)scalar_off;
    (void)compare_flag;
    return 0;
}

static int metaops_parse_opaque_elem_size(const char *nm) {
    const char *p = strstr(nm, "OpaqueTypeIL");
    if (!p) return 0;
    p += strlen("OpaqueTypeIL");
    if (*p != 'j' && *p != 'i' && *p != 'l' && *p != 'm' && *p != 'h' && *p != 't') return 0;
    p++;
    int v = 0, digits = 0;
    while (*p >= '0' && *p <= '9') {
        if (digits == 2) return 0;
        v = v * 10 + (*p - '0');
        p++;
        digits++;
    }
    if (!digits || *p != 'E') return 0;
    return v;
}

/* Read one TensorInfo row offset (in elements) using IndexToOffset over the
 * TensorInfo's sizes/strides arrays.  TensorInfo layout (PyTorch 2.x):
 *   data ptr @0, uint32 sizes[25] @8, uint32 strides[25] @108, int32 dims @208 */
static int metaops_ti_row_offset(const unsigned char *ti, uint64_t row, void **out_data, uint64_t *out_off) {
    void *data = NULL;
    uint32_t sizes[25], strides[25];
    int32_t dims = 0;
    memcpy(&data, ti, sizeof(data));
    memcpy(sizes, ti + 8, sizeof(sizes));
    memcpy(strides, ti + 108, sizeof(strides));
    memcpy(&dims, ti + 208, sizeof(dims));
    if (!data || dims <= 0 || dims > 25) return 0;
    uint64_t lin = row, off = 0;
    for (int i = dims - 1; i >= 1; --i) {
        if (sizes[i] == 0) return 0;
        off += (lin % (uint64_t)sizes[i]) * (uint64_t)strides[i];
        lin /= (uint64_t)sizes[i];
    }
    off += lin * (uint64_t)strides[0];
    if (out_data) *out_data = data;
    if (out_off) *out_off = off;
    return 1;
}

/* Rank real control values only. The caller invalidates both outputs
 * when the input is virtual or the launch exceeds control bounds. */
static int metaops_try_emulate_gather_topk(const char *nm, void **args) {
    if (!nm || !args || !args[0] || !args[1] || !args[2] || !args[4] || !args[6] || !args[8]) return 0;
    const char *gk = strstr(nm, "gatherTopKI");
    if (!gk) return 0;
    uint32_t input_slice_size = 0, k = 0, num_slices = 0;
    uint32_t topk_stride = 1, idx_stride = 1;
    memcpy(&input_slice_size, args[1], 4);
    memcpy(&k, args[2], 4);
    memcpy(&num_slices, args[4], 4);
    memcpy(&topk_stride, args[7], 4);
    memcpy(&idx_stride, args[9], 4);
    if (input_slice_size == 0 || input_slice_size > 4096 || k == 0 || k > 64 || num_slices == 0 ||
        (uint64_t)num_slices * input_slice_size > 65536)
        return 0;

    const char *tp = gk + strlen("gatherTopKI");
    int tsz = 0, is_bf16 = 0, is_fp16 = 0, is_f64 = 0, is_f32 = 0;
    char tc = 0;
    if (strncmp(tp, "N3c108BFloat16E", 15) == 0) {
        tsz = 2;
        is_bf16 = 1;
    } else if (strncmp(tp, "N3c104HalfE", 11) == 0) {
        tsz = 2;
        is_fp16 = 1;
    } else if (*tp == 'd') {
        tsz = 8;
        is_f64 = 1;
    } else if (*tp == 'f') {
        tsz = 4;
        is_f32 = 1;
    } else {
        tc = *tp;
        tsz = metaops_elem_type_size(tc);
        if (tsz <= 0 || tsz > 8) return 0;
    }

    /* Extract the input tensor data pointer (TensorInfo @0) and classify it:
     * untracked -> not our kernel; large virtual input -> no-op (0 RSS, no
     * synthetic writes); small tracked input -> emulate as before. */
    void *in_ptr = NULL;
    memcpy(&in_ptr, args[0], sizeof(in_ptr));
    if (!in_ptr) return 0;
    int in_k = metaops_dev_range_classify(in_ptr, (size_t)tsz);
    if (in_k == 0) return 0;

    /* Check both output allocations before writing any rows. */
    void *chk_top = NULL, *chk_idx = NULL;
    uint64_t chk_off = 0;
    if (!metaops_ti_row_offset((const unsigned char *)args[6], 0, &chk_top, &chk_off)) return 0;
    if (!metaops_ti_row_offset((const unsigned char *)args[8], 0, &chk_idx, &chk_off)) return 0;
    int tk = metaops_dev_range_classify((unsigned char *)chk_top, (size_t)tsz);
    int ik = metaops_dev_range_classify((unsigned char *)chk_idx, 8);
    if (tk == 0 || ik == 0) return 0;

    for (uint32_t r = 0; r < num_slices; ++r) {
        void *topk_data = NULL, *idx_data = NULL;
        uint64_t topk_off = 0, idx_off = 0;
        if (!metaops_ti_row_offset((const unsigned char *)args[6], r, &topk_data, &topk_off)) return 0;
        if (!metaops_ti_row_offset((const unsigned char *)args[8], r, &idx_data, &idx_off)) return 0;
        // The TCP control path ranks actual inputs, including values written
        // by an earlier receive.
        unsigned char best[64][8];
        double scores[64];
        int64_t indices[64];
        {
            uint32_t stride;
            memcpy(&stride, args[5], 4);
            void *base;
            uint64_t offset;
            if (!stride || k > input_slice_size || !metaops_ti_row_offset(args[0], r, &base, &offset))
                return 0;
            for (uint32_t i = 0; i < input_slice_size; i++) {
                unsigned char raw[8] = {0};
                const void *src = (char *)base + (offset + (uint64_t)i * stride) * tsz;
                if (!metaops_dev_range_classify(src, tsz) || metaops_read_control(raw, src, tsz)) return 0;
                double v;
                int64_t iv;
                if (is_fp16 || is_bf16) {
                    uint16_t bits;
                    memcpy(&bits, raw, 2);
                    v = is_fp16 ? metaops_fp16_to_float(bits) : metaops_bf16_to_float(bits);
                } else if (!metaops_elem_read_val(raw, is_f32 ? 'f' : is_f64 ? 'd' : tc, &iv, &v))
                    return 0;
                unsigned j = i < k ? i : k;
                while (j && (*(unsigned char *)args[3] ? v > scores[j - 1] : v < scores[j - 1])) {
                    if (j < k) {
                        scores[j] = scores[j - 1];
                        indices[j] = indices[j - 1];
                        memcpy(best[j], best[j - 1], tsz);
                    }
                    j--;
                }
                if (j < k) {
                    scores[j] = v;
                    indices[j] = i;
                    memcpy(best[j], raw, tsz);
                }
            }
        }
        for (uint32_t j = 0; j < k; ++j) {
            uint64_t eoff = topk_off + (uint64_t)j * (uint64_t)topk_stride;
            void *vp = (unsigned char *)topk_data + eoff * (uint64_t)tsz;
            if (!metaops_dev_range_classify(vp, (size_t)tsz)) return 0;
            metaops_elem_dev_write(vp, best[j], (size_t)tsz);
            int64_t idx = indices[j];
            uint64_t ioff = idx_off + (uint64_t)j * (uint64_t)idx_stride;
            void *ip = (unsigned char *)idx_data + ioff * 8u;
            if (!metaops_dev_range_classify(ip, 8)) return 0;
            metaops_elem_dev_write(ip, &idx, 8);
        }
    }
    return 1;
}

/* Parse the index type size (4 for int32 'i', 8 for int64 'l'/'x') from
 * _cuda_scatter_fill_internal_kernel<OpaqueType<N>, index_t>.
 * In Itanium ABI: NS0_10OpaqueTypeILi4EEE{i|l}Ecl -> three 'E's close
 * Li4E, OpaqueType<...>, and N...E before the index type character. */
static int metaops_parse_scatter_index_size(const char *nm) {
    const char *p = strstr(nm, "OpaqueTypeIL");
    if (!p) return 0;
    p += strlen("OpaqueTypeIL");
    while (*p && *p != 'E')
        p++;
    while (*p == 'E')
        p++;
    char idx_tc = *p;
    if (idx_tc == 'i' || idx_tc == 'j') return 4;
    if (idx_tc == 'l' || idx_tc == 'x' || idx_tc == 'm' || idx_tc == 'y') return 8;
    return 0;
}

/* PyTorch Tensor.scatter_(dim, index, scalar) fill kernel.  Lambda layout:
 * OffsetCalculator<2> @0 (504 bytes), index_ptr @504, index_size @512,
 * self_ptr @528, index_stride @536 (elements), numel @544, src_val @552. */
static int metaops_try_emulate_scatter_fill(const char *nm, void **args) {
    if (!nm || !args || !args[0] || !args[1]) return 0;
    if (!strstr(nm, "_cuda_scatter_fill_internal_kernel")) return 0;
    int n = 0;
    memcpy(&n, args[0], 4);
    if (n <= 0 || n > (1 << 20)) return 0;
    const unsigned char *p = (const unsigned char *)args[1];
    MetaOpsOffsetCalc oc;
    if (!metaops_load_offset_calc(p, 2, &oc)) return 0;
    uint64_t prod = 1;
    for (int d = 0; d < oc.dims; ++d) {
        prod *= (uint64_t)oc.sizes[d];
        if (prod > (1ULL << 31)) return 0;
    }
    if (prod < (uint64_t)n) return 0;
    void *index_ptr = NULL, *self_ptr = NULL;
    int64_t index_stride = 0, numel = 0;
    memcpy(&index_ptr, p + 504, 8);
    memcpy(&self_ptr, p + 528, 8);
    memcpy(&index_stride, p + 536, 8);
    memcpy(&numel, p + 544, 8);
    if (!index_ptr || !self_ptr || index_stride <= 0 || numel <= 0) return 0;
    int esz = metaops_parse_opaque_elem_size(nm);
    if (esz <= 0 || esz > 16) return 0;
    int isz = metaops_parse_scatter_index_size(nm);
    if (isz != 4 && isz != 8) return 0;

    int sk = metaops_dev_range_classify(self_ptr, (size_t)esz);
    int ik = metaops_dev_range_classify(index_ptr, (size_t)isz);
    if (sk == 0 || ik == 0) return 0;

    unsigned char src_val[16];
    memset(src_val, 0, sizeof(src_val));
    memcpy(src_val, p + 552, (size_t)esz);
    for (int i = 0; i < n; ++i) {
        uint32_t off0 = metaops_offset_calc_get(&oc, (uint32_t)i, 0);
        uint32_t off1 = metaops_offset_calc_get(&oc, (uint32_t)i, 1);
        int64_t idx = 0;
        const void *ip = (const unsigned char *)index_ptr + off1;
        if (!metaops_dev_range_classify(ip, (size_t)isz)) return 0;
        if (isz == 4) {
            int32_t idx32 = 0;
            metaops_elem_dev_read(&idx32, ip, 4);
            idx = (int64_t)idx32;
        } else {
            metaops_elem_dev_read(&idx, ip, 8);
        }
        if (idx < 0 || idx >= numel) continue;
        uint64_t boff = (uint64_t)off0 + (uint64_t)idx * (uint64_t)index_stride * (uint64_t)esz;
        void *dp = (unsigned char *)self_ptr + boff;
        if (!metaops_dev_range_classify(dp, (size_t)esz)) return 0;
        metaops_elem_dev_write(dp, src_val, (size_t)esz);
    }
    return 1;
}

static int metaops_nocast_copy_elem_size(const char *nm) {
    const char *base = strstr(nm, "gpu_kernel_impl_nocast");
    if (!base) return 0;
    const char *p = strstr(base, "EUl");
    if (!p) return 0;
    p += 3;
    if (strncmp(p, "N3c108BFloat16E", 15) == 0) return 2;
    if (strncmp(p, "N3c104HalfE", 11) == 0) return 2;
    return metaops_elem_type_size(*p);
}

/* Same-dtype contiguous/transpose copies executed through the nocast
 * elementwise path (gpu_kernel_impl_nocast<direct_copy_kernel_cuda<...>>).
 * Lambda layout: OffsetCalculator<2> @0 (504 bytes), data[0] @504,
 * data[1] @512, functor @520. */
static int metaops_try_emulate_nocast_direct_copy(const char *nm, void **args) {
    if (!nm || !args || !args[0] || !args[1]) return 0;
    if (!strstr(nm, "gpu_kernel_impl_nocast") || !strstr(nm, "direct_copy_kernel_cuda")) return 0;
    int n = 0;
    memcpy(&n, args[0], 4);
    if (n <= 0) return 0;
    int esz = metaops_nocast_copy_elem_size(nm);
    if (esz <= 0 || esz > 16) return 0;
    const unsigned char *p = (const unsigned char *)args[1];
    MetaOpsOffsetCalc oc;
    if (!metaops_load_offset_calc(p, 2, &oc)) return 0;
    uint64_t prod = 1;
    for (int d = 0; d < oc.dims; ++d) {
        prod *= (uint64_t)oc.sizes[d];
        if (prod > (1ULL << 30)) return 0;
    }
    if (prod < (uint64_t)n) return 0;
    void *pout = NULL, *pin = NULL;
    memcpy(&pout, p + 504, 8);
    memcpy(&pin, p + 512, 8);
    if (!pout || !pin) return 0;
    // Collapse the common contiguous prefix of the offset calculators.
    // Copy its validity map once per extent, preserving holes in strided views.
    size_t run = 1;
    for (int d = 0; d < oc.dims; ++d) {
        if (oc.sizes[d] == 1) continue;
        if (oc.strides[d][0] != run * esz || oc.strides[d][1] != run * esz) break;
        run *= oc.sizes[d];
    }
    size_t bytes = (size_t)n * esz;
    if (run >= (size_t)n && metaops_dev_range_classify(pout, bytes)) {
        if (n > (1 << 24) || !metaops_dev_range_classify(pin, bytes))
            return !metaops_apply_range(pout, NULL, bytes, -1);
        return !metaops_apply_range(pout, pin, bytes, 0);
    }
    if (n > (1 << 24) || (size_t)n > run * 65536) return 0;
    for (size_t i = 0; i < (size_t)n; i += run) {
        size_t len = ((size_t)n - i < run ? (size_t)n - i : run) * esz;
        void *dp = (char *)pout + metaops_offset_calc_get(&oc, i, 0);
        const void *sp = (char *)pin + metaops_offset_calc_get(&oc, i, 1);
        if (!metaops_dev_range_classify(dp, len) || !metaops_dev_range_classify(sp, len) ||
            metaops_apply_range(dp, sp, len, 0)) return 0;
    }
    return 1;
}

/* torch.cat fast path: CatArrayBatchedCopy_alignedK_contig.  Inputs are
 * contiguous; the metadata struct carries per-input pointer, output offset
 * along the concat dim, concat-dim size and numel arrays (128 entries each). */
static int metaops_try_emulate_cat_aligned(const char *nm, dim3 gridDim, void **args) {
    if (!nm || !args || !args[0] || !args[1] || !args[2] || !args[3]) return 0;
    int esz = metaops_parse_opaque_elem_size(nm);
    if (esz <= 0 || esz > 16) return 0;
    int n = (int)gridDim.y;
    if (n <= 0 || n > 128) return 0;
    void *pout = NULL;
    memcpy(&pout, args[0], sizeof(pout));
    if (!pout) return 0;
    const unsigned char *meta = (const unsigned char *)args[1];
    const unsigned char *ts = (const unsigned char *)args[2];
    int concat_dim = 0;
    memcpy(&concat_dim, args[3], sizeof(concat_dim));
    if (concat_dim < 0 || concat_dim >= 4) return 0;
    uint32_t sizes[4], strides[4];
    memcpy(sizes, ts, sizeof(sizes));
    memcpy(strides, ts + 16, sizeof(strides));
    uint64_t out_concat_size = sizes[concat_dim];
    uint64_t inner = strides[concat_dim];
    if (out_concat_size == 0 || inner == 0) return 0;

    uint64_t total_elems = 0;
    uint64_t max_out_end_bytes = 0;
    int non_empty_count = 0;
    for (int i = 0; i < n; ++i) {
        void *pin_i = NULL;
        memcpy(&pin_i, meta + 8 * (size_t)i, 8);
        uint32_t numel_i = 0, csz_i = 0, off_i = 0;
        memcpy(&numel_i, meta + 2048 + 4 * (size_t)i, 4);
        memcpy(&csz_i, meta + 1536 + 4 * (size_t)i, 4);
        memcpy(&off_i, meta + 1024 + 4 * (size_t)i, 4);
        /* Skip zero-sized inputs in mixed batches like widths [3, 0, 5]. */
        if (csz_i == 0 || numel_i == 0) continue;
        if (!pin_i) return 0;
        uint64_t row_elems = (uint64_t)csz_i * inner;
        if (row_elems == 0 || (uint64_t)numel_i % row_elems != 0) return 0;
        if ((uint64_t)off_i + (uint64_t)csz_i > out_concat_size) return 0;
        uint64_t in_bytes = (uint64_t)numel_i * (uint64_t)esz;
        int sk = metaops_dev_range_classify(pin_i, (size_t)in_bytes);
        if (sk == 0) return 0;
        uint64_t outer = (uint64_t)numel_i / row_elems;
        uint64_t last_dst_end =
            (((outer - 1) * out_concat_size + (uint64_t)off_i) * inner + row_elems) * (uint64_t)esz;
        if (last_dst_end > max_out_end_bytes) max_out_end_bytes = last_dst_end;
        total_elems += numel_i;
        non_empty_count++;
        if (total_elems > (64ULL << 20)) return 0;
    }
    if (non_empty_count == 0 || max_out_end_bytes == 0) return 1;
    int dk = metaops_dev_range_classify(pout, (size_t)max_out_end_bytes);
    if (dk == 0) return 0;
    if (total_elems * (uint64_t)esz > (128ULL << 20)) return 0;

    const size_t chunk_bytes = 1u << 20;
    int ok = 1;
    for (int i = 0; i < n && ok; ++i) {
        void *pin_i = NULL;
        memcpy(&pin_i, meta + 8 * (size_t)i, 8);
        uint32_t numel_i = 0, csz_i = 0, off_i = 0;
        memcpy(&numel_i, meta + 2048 + 4 * (size_t)i, 4);
        memcpy(&csz_i, meta + 1536 + 4 * (size_t)i, 4);
        memcpy(&off_i, meta + 1024 + 4 * (size_t)i, 4);
        if (csz_i == 0 || numel_i == 0) continue;
        if (!pin_i) {
            ok = 0;
            break;
        }
        uint64_t row_elems = (uint64_t)csz_i * inner;
        uint64_t outer = (uint64_t)numel_i / row_elems;
        uint64_t row_bytes = row_elems * (uint64_t)esz;
        for (uint64_t a = 0; a < outer && ok; ++a) {
            uint64_t src_elem = a * row_elems;
            uint64_t dst_elem = (a * out_concat_size + (uint64_t)off_i) * inner;
            uint64_t done_b = 0;
            while (done_b < row_bytes) {
                size_t seg = (size_t)(row_bytes - done_b);
                if (seg > chunk_bytes) seg = chunk_bytes;
                const unsigned char *sp = (const unsigned char *)pin_i + src_elem * (uint64_t)esz + done_b;
                unsigned char *dp = (unsigned char *)pout + dst_elem * (uint64_t)esz + done_b;
                if (!metaops_dev_range_classify(sp, seg) || !metaops_dev_range_classify(dp, seg)) {
                    ok = 0;
                    break;
                }
                if (metaops_apply_range(dp, sp, seg, 0)) {
                    ok = 0;
                    break;
                }
                done_b += seg;
            }
        }
    }
    return ok;
}

// cudaLaunchKernel supplies no length for argv. Resolve the complete ABI
// before touching any slot. Short registered names encode the same layouts
// as their ATen counterparts, without compiler-generated namespace IDs.
typedef enum { CTRL_REDUCE, CTRL_TOPK, CTRL_SCATTER, CTRL_NOCAST, CTRL_ELEMENT, CTRL_CAT } CtrlKind;
typedef struct {
    CtrlKind kind;
    int output_width, pointers;
    dim3 grid;
    void *argv[10];
    _Alignas(8) unsigned char payload[3072];
    char name[];
} CtrlLaunch;

static const char *ctrl_prefix(const char *name, const char *prefix) {
    size_t n = strlen(prefix);
    return !strncmp(name, prefix, n) ? name + n : NULL;
}
static int ctrl_type(const char *p, const char *end) {
    if (!p) return 0;
    if (metaops_elem_type_size(*p) && !strcmp(p + 1, end)) return metaops_elem_type_size(*p);
    const char *rest = ctrl_prefix(p, "N3c108BFloat16E");
    if (!rest) rest = ctrl_prefix(p, "N3c104HalfE");
    return rest && !strcmp(rest, end) ? 2 : 0;
}

// Only the unsigned 32-bit TensorInfo layout has 212 bytes per descriptor.
static int ctrl_topk_layout(const char *nm) {
    const char *t = ctrl_prefix(nm, "gatherTopKI");
    if (t) return ctrl_type(t, "");
    t = ctrl_prefix(nm, "_ZN2at6native10gatherTopKI");
    if (!t) return 0;
    const char *dim = strstr(t, "jLi");
    if (!dim || !ctrl_type(t, dim)) return 0;
    const char *tail = dim + 3;
    if (*tail == 'n') ++tail;
    if (!*tail || !strchr("123", *tail)) return 0;
    tail = ctrl_prefix(tail + 1, "ELb");
    if (!tail || (*tail != '0' && *tail != '1') ||
        strcmp(tail + 1, "EEEvNS_4cuda6detail10TensorInfoIT_T0_EES6_S6_bS6_S6_S7_S6_NS4_IlS6_EES6_"))
        return 0;
    return ctrl_type(t, dim);
}

static int ctrl_nocast_layout(const char *nm) {
    const char *t = ctrl_prefix(nm, "gpu_kernel_impl_nocastEUl");
    if (t) return ctrl_type(t, "_direct_copy_kernel_cuda");
    t = ctrl_prefix(nm, "_ZN2at6native18elementwise_kernelILi128ELi");
    if (!t || (*t != '2' && *t != '4')) return 0;
    t = ctrl_prefix(t + 1, "EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_"
                           "18TensorIteratorBaseEENKUlvE");
    if (!t) return 0;
    // The two lambda discriminators vary with the scalar dispatch case.
    for (int i = 0; i < 2; ++i) {
        while (*t >= '0' && *t <= '9') ++t;
        t = ctrl_prefix(t, i ? "_clEvEUl" : "_clEvENKUlvE");
        if (!t) return 0;
    }
    return ctrl_type(t, "E_EEvS4_RKT_EUliE_EEviT1_");
}

static int ctrl_cat_layout(const char *nm) {
    const char *t = ctrl_prefix(nm, "CatArrayBatchedCopy_alignedK_contigOpaqueTypeILi");
    if (t) return *t && strchr("1248", *t) && !strcmp(t + 1, "E") ? *t - '0' : 0;
    t = ctrl_prefix(nm, "_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c"
                        "35CatArrayBatchedCopy_alignedK_contigINS1_10OpaqueTypeILj");
    if (!t || !*t || !strchr("1248", *t)) return 0;
    int width = *t - '0';
    t = ctrl_prefix(t + 1, "EEEjLi");
    if (!t || !*t || !strchr("1234", *t) ||
        strcmp(t + 1, "ELi128ELi1ELi16EEEvPT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEE"
                      "NS1_16TensorSizeStrideIS8_Lj4EEEiS8_")) return 0;
    return width;
}

static int ctrl_element_layout(const char *nm, size_t sizes[10]) {
    const char *p = ctrl_prefix(nm, "vectorized_elementwise_kernel");
    const char *mangled = ctrl_prefix(nm, "_ZN2at6native29vectorized_elementwise_kernelILi");
    if (mangled) {
        if (!*mangled || !strchr("1248", *mangled) || mangled[1] != 'E') return 0;
        p = ctrl_prefix(mangled + 2, "NS0_");
    }
    if (!p) return 0;
    enum { SCALAR, PAIR, UNARY, COMPARE_SCALAR, COMPARE_PAIR, BINARY };
    static const struct {
        const char *name;
        int arity, capture;
    } layouts[] = {
        {"FillFunctor", 1, SCALAR},
        {"CUDAFunctorOnSelf_add", 2, PAIR}, {"CUDAFunctorOnOther_add", 2, PAIR},
        {"AUnaryFunctor", 2, UNARY}, {"BUnaryFunctor", 2, UNARY},
        {"compare_scalar_kernel", 2, COMPARE_SCALAR},
        {"CUDAFunctor_add", 3, SCALAR}, {"CUDAFunctor_sub", 3, SCALAR},
        {"CompareFunctor", 3, COMPARE_PAIR}, {"BinaryFunctor", 3, BINARY},
    };
    for (size_t i = 0; i < sizeof(layouts) / sizeof(*layouts); ++i) {
        const char *name = layouts[i].name;
        char token[48];
        if (mangled)
            snprintf(token, sizeof(token), "%zu%sI", strlen(name), name);
        else
            snprintf(token, sizeof(token), "%sI", name);
        const char *t = ctrl_prefix(p, token);
        if (!t) continue;
        int w = metaops_elem_type_size(*t);
        if (!w) return 0;
        int arity = layouts[i].arity, capture = layouts[i].capture;
        int output = capture == COMPARE_SCALAR || capture == COMPARE_PAIR ? 1 : w;
        const char *tail = t + 1;
        if (capture == UNARY || capture == BINARY) {
            if (t[1] != t[0] || !(output = metaops_elem_type_size(t[2]))) return 0;
            const char *ops[] = {"SubFunctor", "AddFunctor", "MulFunctor", "DivFunctor",
                                 "MaximumFunctor", "MinimumFunctor", "CompareEqFunctor",
                                 "CompareLtFunctor", "CompareLeFunctor", "CompareGtFunctor",
                                 "CompareGeFunctor", "BitwiseAndFunctor", "BitwiseXorFunctor",
                                 "BitwiseOrFunctor"};
            tail = NULL;
            for (size_t j = 0; j < sizeof(ops) / sizeof(*ops); ++j) {
                if (mangled)
                    snprintf(token, sizeof(token), "NS0_%zu%sI%cEE", strlen(ops[j]), ops[j], *t);
                else
                    snprintf(token, sizeof(token), "%sI%cE", ops[j], *t);
                if ((tail = ctrl_prefix(t + 3, token))) break;
            }
            // The comparison kernel has a compiler-local namespace.
            if (!tail && control_compare_signature(nm)) tail = strstr(t, "EESt5array");
            if (!tail) return 0;
        }
        if (mangled) {
            snprintf(token, sizeof(token), "EESt5arrayIPcLm%dEELb", arity);
            tail = ctrl_prefix(tail, token);
            if (!tail || (strcmp(tail, "0EEEviT0_T1_") && strcmp(tail, "1EEEviT0_T1_"))) return 0;
        } else if (*tail)
            return 0;
        sizes[0] = 4;
        switch (capture) {
        case COMPARE_SCALAR: sizes[1] = metaops_elem_align(4, w) + w; break;
        case COMPARE_PAIR: sizes[1] = 4; break;
        case BINARY: sizes[1] = 1; break;
        case SCALAR: sizes[1] = w; break;
        case PAIR: case UNARY: sizes[1] = 2 * w; break;
        }
        sizes[2] = arity * sizeof(void *);
        return output;
    }
    return 0;
}

static void ctrl_invalidate(const void *field, size_t count, size_t width) {
    void *out;
    memcpy(&out, field, sizeof(out));
    if (width && count && count <= SIZE_MAX / width && metaops_dev_range_classify(out, count * width))
        (void)metaops_apply_range(out, NULL, count * width, -1);
}

static void ctrl_fallback(CtrlLaunch *k) {
    void **a = k->argv;
    int n;
    if (k->kind == CTRL_REDUCE) {
        MetaOpsReduceConfig cfg;
        int off;
        metaops_parse_reduce_config(k->name, a[0], &cfg, &off);
        size_t base = (off + sizeof(cfg) + 404 + 504 + 7) & ~(size_t)7;
        if (cfg.num_outputs > 0)
            ctrl_invalidate((char *)a[0] + base + 8, cfg.num_outputs, k->output_width);
    } else if (k->kind == CTRL_TOPK) {
        uint32_t top, slices;
        memcpy(&top, a[2], 4);
        memcpy(&slices, a[4], 4);
        ctrl_invalidate(a[6], (size_t)top * slices, k->output_width);
        ctrl_invalidate(a[8], (size_t)top * slices, 8);
    } else if (k->kind == CTRL_SCATTER) {
        int64_t count;
        memcpy(&count, (char *)a[1] + 544, 8);
        if (count > 0) ctrl_invalidate((char *)a[1] + 528, count, k->output_width);
    } else if (k->kind == CTRL_CAT) {
        uint32_t sizes[4];
        memcpy(sizes, a[2], sizeof(sizes));
        size_t count = 1;
        for (int d = 0; d < 4; d++)
            if (__builtin_mul_overflow(count, sizes[d], &count)) return;
        ctrl_invalidate(a[0], count, k->output_width);
    } else {
        memcpy(&n, a[0], 4);
        if (n <= 0) return;
        if (k->kind == CTRL_NOCAST) {
            MetaOpsOffsetCalc oc;
            if (!metaops_load_offset_calc(a[1], 2, &oc)) return;
            size_t dense = k->output_width;
            for (int d = 0; d < oc.dims; d++)
                for (int j = 0; j < oc.dims; j++)
                    if (oc.strides[j][0] == dense && oc.sizes[j] > 1) dense *= oc.sizes[j];
            if (dense >= (size_t)n * k->output_width)
                ctrl_invalidate((char *)a[1] + 504, n, k->output_width);
        } else {
            int width = k->output_width;
            if (a[6] && !metaops_dtype_size(*(unsigned char *)a[6], &width)) return;
            ctrl_invalidate(a[2], n, width);
        }
    }
}

static int run_ctrl(void *data) {
    CtrlLaunch *k = data;
    void **a = k->argv;
    const char *nm = k->name;
    virtual_input = ctrl_io_error = 0;
    int ok = 0;
    switch (k->kind) {
    case CTRL_REDUCE: ok = metaops_try_emulate_reduce_kernel(nm, a); break;
    case CTRL_TOPK: ok = metaops_try_emulate_gather_topk(nm, a); break;
    case CTRL_SCATTER: ok = metaops_try_emulate_scatter_fill(nm, a); break;
    case CTRL_NOCAST: ok = metaops_try_emulate_nocast_direct_copy(nm, a); break;
    case CTRL_ELEMENT: ok = metaops_try_emulate_elementwise_kernel(nm, a, k->pointers); break;
    case CTRL_CAT: ok = metaops_try_emulate_cat_aligned(nm, k->grid, a); break;
    }
    // Emulation is optional. The launch boundary always submits modeled time.
    if (!ok || ctrl_io_error || virtual_input) ctrl_fallback(k);
    return 0;
}

static int launch_ctrl(const char *nm, dim3 grid, void **args, void *stream) {
    size_t sizes[10] = {0};
    CtrlKind kind;
    int width = 0;
    if (!nm || !args) return 0;
    const char *scatter = ctrl_prefix(nm, "_cuda_scatter_fill_internal_kernelOpaqueTypeILi");
    if (control_sum_signature(nm) || !strcmp(nm, "reduce_kernel_sum_functor8ReduceOpIl")) {
        kind = CTRL_REDUCE;
        width = 8;
        sizes[0] = control_sum_signature(nm) ? sizeof(ControlSumLong) : 1040;
    } else if ((width = ctrl_topk_layout(nm))) {
        kind = CTRL_TOPK;
        sizes[0] = sizes[6] = sizes[8] = 212;
        sizes[1] = sizes[2] = sizes[4] = sizes[5] = sizes[7] = sizes[9] = 4;
        sizes[3] = 1;
    } else if (scatter && *scatter && strchr("1248", *scatter) &&
               (!strcmp(scatter + 1, "El") || !strcmp(scatter + 1, "Ei"))) {
        width = *scatter - '0';
        kind = CTRL_SCATTER;
        sizes[0] = 4;
        sizes[1] = 552 + width;
    } else if ((width = ctrl_nocast_layout(nm))) {
        kind = CTRL_NOCAST;
        sizes[0] = 4;
        sizes[1] = 520;
    } else if (control_cast_signature(nm)) {
        kind = CTRL_ELEMENT;
        sizes[0] = 4;
        sizes[1] = 1;
        sizes[2] = 16;
        sizes[5] = sizes[6] = 8;
    } else if ((width = ctrl_element_layout(nm, sizes))) {
        kind = CTRL_ELEMENT;
    } else if ((width = ctrl_cat_layout(nm))) {
        if (!grid.y || grid.y > 128) return 0;
        kind = CTRL_CAT;
        sizes[0] = 8;
        sizes[1] = 2048 + 4 * grid.y;
        sizes[2] = 32;
        sizes[3] = 4;
    } else {
        if (getenv("METAOPS_STRICT")) fprintf(stderr, "[metaops] unmodeled kernel %s\n", nm);
        return 0;
    }
    CtrlLaunch *k = calloc(1, sizeof(*k) + strlen(nm) + 1);
    if (!k) return 2;
    strcpy(k->name, nm);
    k->grid = grid;
    k->kind = kind;
    k->output_width = width;
    k->pointers = sizes[2] / sizeof(void *);
    size_t pos = 0;
    for (int i = 0; i < 10; i++)
        if (sizes[i]) {
            if (!args[i] || pos + sizes[i] > sizeof(k->payload)) {
                free(k);
                return 0;
            }
            k->argv[i] = k->payload + pos;
            memcpy(k->argv[i], args[i], sizes[i]);
            pos += (sizes[i] + 23) & ~(size_t)7;
        }
    return metaops_kernel(stream, run_ctrl, k);
}
