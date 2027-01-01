// Face Studio: photo edit with FLUX.2 [klein] 4B (GGUF) through stable-diffusion.cpp, one call per edit.
// The photo goes in as a reference image (in-context edit), not as img2img noise.
#include <jni.h>
#include <string>
#include <vector>
#include "stable-diffusion.h"

namespace {
std::string str(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}
std::string g_error;
}  // namespace

// Returns RGB bytes of the edited image (same width and height as the photo), or null; see lastError.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_example_facestudio_KleinNative_edit(JNIEnv* env, jobject, jstring diffusion, jstring llm, jstring vae,
                                             jstring backend, jint threads, jstring prompt, jbyteArray rgb,
                                             jint width, jint height, jint steps, jlong seed) {
    g_error.clear();
    std::string d = str(env, diffusion), l = str(env, llm), v = str(env, vae), b = str(env, backend), p = str(env, prompt);
    if (width % 64 || height % 64 || env->GetArrayLength(rgb) != width * height * 3) {
        g_error = "photo size must be a multiple of 64 and RGB";
        return nullptr;
    }
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 3);
    env->GetByteArrayRegion(rgb, 0, static_cast<jsize>(pixels.size()), reinterpret_cast<jbyte*>(pixels.data()));

    sd_ctx_params_t cp;
    sd_ctx_params_init(&cp);
    cp.diffusion_model_path = d.c_str();
    cp.llm_path             = l.c_str();
    cp.vae_path             = v.c_str();
    cp.n_threads            = threads;
    cp.enable_mmap          = true;
    cp.auto_fit             = true;
    cp.backend              = b.empty() ? nullptr : b.c_str();
    cp.params_backend       = "te=disk";  // text encoder streamed from storage: never resident beside the DiT
    sd_ctx_t* ctx = new_sd_ctx(&cp);
    if (!ctx) { g_error = "could not load the photo editing AI"; return nullptr; }

    sd_image_t ref{static_cast<uint32_t>(width), static_cast<uint32_t>(height), 3, pixels.data()};
    sd_img_gen_params_t gp;
    sd_img_gen_params_init(&gp);
    gp.prompt                            = p.c_str();
    gp.negative_prompt                   = "";
    gp.ref_images                        = &ref;
    gp.ref_images_count                  = 1;
    gp.width                             = width;
    gp.height                            = height;
    gp.seed                              = seed;
    gp.batch_count                       = 1;
    gp.sample_params.sample_steps        = steps;
    gp.sample_params.sample_method       = EULER_SAMPLE_METHOD;
    gp.sample_params.guidance.txt_cfg    = 1.0f;  // klein is distilled: no CFG
    gp.vae_tiling_params.enabled         = true;  // bounds VAE memory on 8 GB phones

    sd_image_t* out = nullptr;
    int count = 0;
    bool ok = generate_image(ctx, &gp, &out, &count);
    jbyteArray result = nullptr;
    if (ok && count > 0 && out[0].data && out[0].channel == 3) {
        jsize n = static_cast<jsize>(out[0].width * out[0].height * 3);
        result = env->NewByteArray(n);
        env->SetByteArrayRegion(result, 0, n, reinterpret_cast<const jbyte*>(out[0].data));
    } else {
        g_error = "photo edit failed";
    }
    if (out) free_sd_images(out, count);
    free_sd_ctx(ctx);
    return result;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_facestudio_KleinNative_lastError(JNIEnv* env, jobject) {
    return env->NewStringUTF(g_error.c_str());
}
