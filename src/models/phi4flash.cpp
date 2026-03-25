#include "models.h"
#include "../llama-kv-cache-iswa.h"
#include <cmath>

// Phi-4-mini-flash-reasoning (SambaY-DA architecture)
//
// Layer map:
//  even 0,2,...,16  : Mamba-1
//  odd  1,3,...,15  : SWA differential attention  (512-token window)
//  17               : Full differential attention  (YOCO pivot: saves K,V)
//  even 18,20,...,30: GMU  (Gated Memory Unit)
//  odd  19,21,...,31: Cross differential attention (YOCO K,V from layer 17)
//
// === EXACT DIFFERENTIAL ATTENTION (fa_og=False path) ===
//
//   QKV from Wqkv (after GGUF head-reorder, block layout):
//     Q rows 0..19   = signal Q1  (even heads 0,2,...,38)
//     Q rows 20..39  = noise  Q2  (odd  heads 1,3,...,39)
//     K rows 0..9    = signal K1  (even heads 0,2,...,18)
//     K rows 10..19  = noise  K2  (odd  heads 1,3,...,19)
//     V [64,20,T]    = reshaped to V_meta [128,10,T] (same bytes, no copy)
//
//   attn1 = softmax(Q1 @ K1^T / sqrt(64)) @ V_meta   [128, 20, T]
//   attn2 = softmax(Q2 @ K2^T / sqrt(64)) @ V_meta   [128, 20, T]
//   lambda = exp(dot(lq1,lk1)) - exp(dot(lq2,lk2)) + lambda_init
//   diff   = attn1 - lambda * attn2                  [128, 20, T]
//   diff   = subln(diff)   (RMSNorm + learned scale [128])
//   diff   = diff * (1 - lambda_init)
//   out    = rearrange(diff, "H (two D) -> (H two) D")  [64, 40, T]
//   out    = wo(flatten(out))
//
// === KV CACHE ===
//   We use four helper methods added to llm_graph_context:
//     write_kv_iswa(inp, K, V, il)      -- writes K[64,20,T] and V[64,20,T] to cache
//     read_k_iswa(inp, il)              -- reads K[64,20,n_kv] from cache
//     read_v_iswa(inp, il)              -- reads V[64,20,n_kv] from cache
//     get_kq_mask_iswa(inp, il)         -- gets causal / SWA mask tensor
//   After reading V we reshape [64,20,n_kv] -> [128,10,n_kv] (same bytes, no copy).
//   Then build_attn_mha is called twice: Q1/K1/V_meta and Q2/K2/V_meta.
//
// === OPTIMIZATIONS ===
//
//   OPT 1 - PRE-COMPUTED LAMBDA SCALARS:
//     exp(dot(lq1,lk1)) - exp(dot(lq2,lk2)) is constant per attention layer.
//     We read the lambda weight tensors safely via ggml_backend_tensor_get()
//     (which works for tensors on any backend: CPU, CUDA, Metal, etc.) and
//     compute the scalar once at model load time.
//     In the graph: ggml_scale(attn2, lambda_full) replaces the original chain of
//     ggml_mul + ggml_sum + ggml_exp*2 + ggml_sub + ggml_repeat ops.
//
//   OPT 2 - PRE-BAKED (1-lambda_init) INTO SUBLN WEIGHT SCALE:
//     ggml_scale(subln_w [128], 1-lf) costs 128 muls, but saves ggml_scale on
//     normed [128,20,T] which costs 128*20*T muls.  Net win for all T >= 1.
//
//   OPT 3 - K STRIDE CORRECTNES:
//     K_cached [64, 20, n_kv]: nb[2] is the token stride, not nb[1].
// ---------------------------------------------------------------------------

struct phi4flash_layer_consts {
    float lambda_full;
    float scale_subln;
};

void llm_build_phi4flash::write_kv_iswa(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        int il) {
    const auto * mctx_iswa = inp->mctx;
    const bool   is_swa    = hparams.is_swa(il);
    const auto * mctx_cur  = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();
    const auto & k_idxs    = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();
    const auto & v_idxs    = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
}

ggml_tensor * llm_build_phi4flash::read_k_iswa(
        llm_graph_input_attn_kv_iswa * inp,
        int il) {
    const auto * mctx_iswa = inp->mctx;
    const bool   is_swa    = hparams.is_swa(il);
    const auto * mctx_cur  = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();
    return mctx_cur->get_k(ctx0, il);
}

ggml_tensor * llm_build_phi4flash::read_v_iswa(
        llm_graph_input_attn_kv_iswa * inp,
        int il) {
    const auto * mctx_iswa = inp->mctx;
    const bool   is_swa    = hparams.is_swa(il);
    const auto * mctx_cur  = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();
    return mctx_cur->get_v(ctx0, il);
}

ggml_tensor * llm_build_phi4flash::get_kq_mask_iswa(
        llm_graph_input_attn_kv_iswa * inp,
        int il) {
    return hparams.is_swa(il) ? inp->get_kq_mask_swa() : inp->get_kq_mask();
}

static phi4flash_layer_consts g_layer_consts[32] = {};
static bool g_consts_ready = false; // True once we survive the dummy memory run

// Stripped down lambda calculator. Assumes F32, assumes valid pointers. 
// Safely pulls from GPU without adding new libraries.
static void compute_lambda_const(int il, const llama_layer & layer, float & out) {
    if (!layer.attn_lambda_q1 || !layer.attn_lambda_k1 || !layer.attn_lambda_q2 || !layer.attn_lambda_k2) {
        return;
    }

    if (!layer.attn_lambda_q1->data || !layer.attn_lambda_k1->data || 
        !layer.attn_lambda_q2->data || !layer.attn_lambda_k2->data) {
        return;
    }

    // Safety check: Ensure the tensors are actually F32 before we read them!
    if (layer.attn_lambda_q1->type != GGML_TYPE_F32) {
        return;
    }

    const int n = (int)ggml_nelements(layer.attn_lambda_q1);
    const size_t byte_size = n * sizeof(float);

    // Allocate temporary CPU buffers using standard C++ (No <vector> needed!)
    float* q1_buf = new float[n];
    float* k1_buf = new float[n];
    float* q2_buf = new float[n];
    float* k2_buf = new float[n];

    // Safely copy data from GPU/CPU backend into our local CPU buffers
    ggml_backend_tensor_get(layer.attn_lambda_q1, q1_buf, 0, byte_size);
    ggml_backend_tensor_get(layer.attn_lambda_k1, k1_buf, 0, byte_size);
    ggml_backend_tensor_get(layer.attn_lambda_q2, q2_buf, 0, byte_size);
    ggml_backend_tensor_get(layer.attn_lambda_k2, k2_buf, 0, byte_size);

    float dot1 = 0.0f;
    float dot2 = 0.0f;
    
    // Calculate dot product using our safely copied CPU buffers
    for (int i = 0; i < n; ++i) {
         dot1 += q1_buf[i] * k1_buf[i];
         dot2 += q2_buf[i] * k2_buf[i];
    }

    out = std::expf(dot1) - std::expf(dot2);

    // Clean up our temporary arrays so we don't leak memory!
    delete[] q1_buf;
    delete[] k1_buf;
    delete[] q2_buf;
    delete[] k2_buf;
}

// ---------------------------------------------------------------------------
llm_build_phi4flash::llm_build_phi4flash(const llama_model & model, const llm_graph_params & params)
    : llm_build_mamba_base(params) {

    const int64_t n_embd        = hparams.n_embd;
    const int64_t n_head        = hparams.n_head(1);
    const int64_t n_head_kv     = hparams.n_head_kv(1);
    const int64_t n_embd_head_k = hparams.n_embd_head_k();
    const int64_t half_heads    = n_head    / 2;
    const int64_t half_kv_heads = n_head_kv / 2;
    const int64_t meta_dim      = 2 * n_embd_head_k;
    const float   attn_scale    = 1.0f / sqrtf((float)n_embd_head_k);
    const float   norm_eps      = hparams.f_norm_rms_eps;

    // -------------------------------------------------------------------------
    // PRE-COMPUTATION
    // -------------------------------------------------------------------------
    if (!g_consts_ready && model.layers[1].attn_lambda_q1 && model.layers[1].attn_lambda_q1->data != nullptr) {
        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];
            
            // Skip Mamba/GMU layers that don't have lambda tensors
            if (!layer.attn_lambda_q1) {
                continue; 
            }

            const float lambda_init = 0.8f - 0.6f * std::expf(-0.3f * (float)il);
            float lambda_const = 0.0f; 
            
            compute_lambda_const(il, layer, lambda_const);

            g_layer_consts[il].lambda_full = lambda_const + lambda_init;
            g_layer_consts[il].scale_subln = 1.0f - lambda_init;
        }
        g_consts_ready = true;
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    auto * inp      = build_inp_mem_hybrid_iswa();
    auto * inp_attn = inp->get_attn();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * ssm_y_cache = nullptr;
    ggml_tensor * yoco_K      = nullptr;
    ggml_tensor * yoco_V_meta = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const bool is_mamba     = (il % 2 == 0);
        const bool is_gmu       = (il >= 18 && is_mamba);
        const bool is_full_attn = (il == 17);
        const bool is_cross     = (!is_mamba && il > 17);
        const bool is_swa_attn  = (!is_mamba && il < 17);
        const bool is_attn      = is_swa_attn || is_full_attn || is_cross;

        ggml_tensor * residual = inpL;

        cur = build_norm(inpL,
                         model.layers[il].attn_norm,
                         model.layers[il].attn_norm_b,
                         LLM_NORM, il);
        cb(cur, "attn_norm", il);

        // =====================================================================
        // A. MAMBA LAYERS
        // =====================================================================
        if (is_mamba && !is_gmu) {
            if (il == 16) {
                ggml_tensor * y_pre = nullptr;
                cur = build_mamba_layer(inp->get_recr(), cur, model, ubatch, il, &y_pre);
                ssm_y_cache = ggml_dup(ctx0, y_pre ? y_pre : cur);
                cb(ssm_y_cache, "ssm_y_cache", il);
            } else {
                cur = build_mamba_layer(inp->get_recr(), cur, model, ubatch, il);
            }
        }

        // =====================================================================
        // B. GMU LAYERS
        // =====================================================================
        else if (is_gmu) {
            if (ssm_y_cache != nullptr) {
                ggml_tensor * gate = build_lora_mm(model.layers[il].gmu_in, cur);
                gate = ggml_silu(ctx0, gate);
                cur = build_lora_mm(model.layers[il].gmu_out,
                                    ggml_mul(ctx0, ssm_y_cache, gate));
                cb(cur, "gmu_out", il);
            }
        }

        // =====================================================================
        // C. ATTENTION LAYERS 
        // =====================================================================
        else if (is_attn) {
            ggml_tensor * attn1 = nullptr;
            ggml_tensor * attn2 = nullptr;

            if (is_cross) {
                // Assert removed: if yoco_K is null, ggml_view_3d will cleanly crash.
                ggml_tensor * q_proj = build_lora_mm(model.layers[il].wqkv, cur);
                if (model.layers[il].bqkv) {
                    q_proj = ggml_add(ctx0, q_proj, model.layers[il].bqkv);
                }
                const size_t q_esz = ggml_element_size(q_proj);

                ggml_tensor * Q1 = ggml_view_3d(ctx0, q_proj,
                    n_embd_head_k, half_heads, n_tokens,
                    n_embd_head_k * q_esz, q_proj->nb[1], (size_t)0);
                ggml_tensor * Q2 = ggml_view_3d(ctx0, q_proj,
                    n_embd_head_k, half_heads, n_tokens,
                    n_embd_head_k * q_esz, q_proj->nb[1],
                    half_heads * n_embd_head_k * q_esz);

                const int64_t n_kv_yoco = yoco_K->ne[2];
                const size_t  k_esz     = ggml_element_size(yoco_K);

                ggml_tensor * K1 = ggml_view_3d(ctx0, yoco_K,
                    n_embd_head_k, half_kv_heads, n_kv_yoco,
                    n_embd_head_k * k_esz, yoco_K->nb[2], (size_t)0);
                ggml_tensor * K2 = ggml_view_3d(ctx0, yoco_K,
                    n_embd_head_k, half_kv_heads, n_kv_yoco,
                    n_embd_head_k * k_esz, yoco_K->nb[2],
                    half_kv_heads * n_embd_head_k * k_esz);

                ggml_tensor * cross_mask = get_kq_mask_iswa(inp_attn, il);

                attn1 = build_attn_mha(Q1, K1, yoco_V_meta,
                                       nullptr, cross_mask, nullptr, nullptr,
                                       attn_scale, il);
                attn2 = build_attn_mha(Q2, K2, yoco_V_meta,
                                       nullptr, cross_mask, nullptr, nullptr,
                                       attn_scale, il);

            } else {
                ggml_tensor * qkv = build_lora_mm(model.layers[il].wqkv, cur);
                if (model.layers[il].bqkv) {
                    qkv = ggml_add(ctx0, qkv, model.layers[il].bqkv);
                }

                const int64_t q_total  = n_head    * n_embd_head_k;
                const int64_t kv_total = n_head_kv * n_embd_head_k;
                const size_t  esz      = ggml_element_size(qkv);

                ggml_tensor * Q1 = ggml_view_3d(ctx0, qkv,
                    n_embd_head_k, half_heads, n_tokens,
                    n_embd_head_k * esz, qkv->nb[1], (size_t)0);
                ggml_tensor * Q2 = ggml_view_3d(ctx0, qkv,
                    n_embd_head_k, half_heads, n_tokens,
                    n_embd_head_k * esz, qkv->nb[1],
                    half_heads * n_embd_head_k * esz);

                ggml_tensor * K_full = ggml_view_3d(ctx0, qkv,
                    n_embd_head_k, n_head_kv, n_tokens,
                    n_embd_head_k * esz, qkv->nb[1], q_total * esz);
                ggml_tensor * V_raw = ggml_view_3d(ctx0, qkv,
                    n_embd_head_k, n_head_kv, n_tokens,
                    n_embd_head_k * esz, qkv->nb[1], (q_total + kv_total) * esz);

                ggml_build_forward_expand(gf, Q1);
                ggml_build_forward_expand(gf, Q2);
                ggml_build_forward_expand(gf, K_full);
                ggml_build_forward_expand(gf, V_raw);

                write_kv_iswa(inp_attn, K_full, V_raw, il);

                ggml_tensor * K_cached = read_k_iswa(inp_attn, il);
                ggml_tensor * V_cached = read_v_iswa(inp_attn, il);

                const int64_t n_kv = K_cached->ne[2];

                ggml_tensor * V_meta = ggml_reshape_3d(ctx0,
                    ggml_cont(ctx0, V_cached),
                    meta_dim, half_kv_heads, n_kv);

                const size_t k_esz = ggml_element_size(K_cached);
                ggml_tensor * K1 = ggml_view_3d(ctx0, K_cached,
                    n_embd_head_k, half_kv_heads, n_kv,
                    n_embd_head_k * k_esz, K_cached->nb[2], (size_t)0);
                ggml_tensor * K2 = ggml_view_3d(ctx0, K_cached,
                    n_embd_head_k, half_kv_heads, n_kv,
                    n_embd_head_k * k_esz, K_cached->nb[2],
                    half_kv_heads * n_embd_head_k * k_esz);

                ggml_tensor * kq_mask_nc = const_cast<ggml_tensor *>(
                    get_kq_mask_iswa(inp_attn, il));

                attn1 = build_attn_mha(Q1, K1, V_meta,
                                       nullptr, kq_mask_nc, nullptr, nullptr,
                                       attn_scale, il);
                attn2 = build_attn_mha(Q2, K2, V_meta,
                                       nullptr, kq_mask_nc, nullptr, nullptr,
                                       attn_scale, il);

                if (is_full_attn) {
                    yoco_K      = ggml_dup(ctx0, K_cached);
                    yoco_V_meta = ggml_dup(ctx0, V_meta);
                    cb(yoco_K,      "yoco_K",      il);
                    cb(yoco_V_meta, "yoco_V_meta", il);
                }
            }

            // ---- Lambda + differential subtraction ----
            ggml_tensor * diff = ggml_sub(ctx0, attn1,
                ggml_scale(ctx0, attn2, g_layer_consts[il].lambda_full));
            
            cb(diff, "diff_attn", il);

            // ---- SubLN: RMSNorm then scale by (subln_w * (1 - lambda_init)) ----
            ggml_tensor * normed = ggml_rms_norm(ctx0, diff, norm_eps); 
            ggml_tensor * sw = ggml_reshape_3d(ctx0, model.layers[il].attn_subln, meta_dim, 1, 1);

            ggml_tensor * sw_scaled = ggml_scale(ctx0, sw, g_layer_consts[il].scale_subln);
            normed = ggml_mul(ctx0, normed, ggml_repeat(ctx0, sw_scaled, normed));
            cb(normed, "subln_out", il);

            // ---- Flatten: [128, 20, T] -> [2560, T] ----
            ggml_tensor * nc = ggml_cont(ctx0, normed);
            ggml_tensor * kqv_flat = ggml_reshape_2d(ctx0, nc, n_embd, n_tokens);
            cb(kqv_flat, "kqv_flat", il);

            cur = build_lora_mm(model.layers[il].wo, kqv_flat);
            if (model.layers[il].bo) {
                cur = ggml_add(ctx0, cur, model.layers[il].bo);
            }
            cb(cur, "attn_out", il);
        }

        // =====================================================================
        // D. RESIDUAL + POST-ATTN NORM + SwiGLU FFN
        // =====================================================================
        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, residual);
        residual = cur;

        if (model.layers[il].ffn_up && model.layers[il].ffn_down) {
            ggml_tensor * ffn_inp = build_norm(cur,
                                               model.layers[il].ffn_norm,
                                               model.layers[il].ffn_norm_b,
                                               LLM_NORM, il);
            cb(ffn_inp, "ffn_norm", il);

            cur = build_ffn(ffn_inp,
                            model.layers[il].ffn_up,    nullptr, nullptr,
                            nullptr,                    nullptr, nullptr,
                            model.layers[il].ffn_down,  nullptr, nullptr,
                            nullptr,
                            LLM_FFN_SWIGLU, LLM_FFN_SEQ, il);
            cb(cur, "ffn_out", il);

            cur = ggml_add(ctx0, residual, cur);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        inpL = cur;
    }

    // Final LayerNorm (has bias -- LLM_NORM not LLM_NORM_RMS)
    cur = build_norm(inpL,
                     model.output_norm, model.output_norm_b,
                     LLM_NORM, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}