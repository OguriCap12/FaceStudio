// Local prompt helper: Qwen3 1.7B (Apache-2.0, int4, ~1 GB) on the CPU through LiteRT-LM turns a short idea
// into the long, concrete prompt that small image and video models follow best.
package com.example.facestudio

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.SessionConfig
import java.io.File

const val HELPER_FILE = "Qwen3-1.7B_dynamic_wi4b32_afp32.litertlm"
const val HELPER_URL = "https://huggingface.co/litert-community/Qwen3-1.7B/resolve/main/$HELPER_FILE"

private const val EDIT = """You rewrite photo-edit requests for a small image-editing AI that only understands plain, literal English.
The user gives a short or messy request about THEIR photo. Reply with ONE instruction, 35 to 60 words:
start with the exact change as a command, then name what it should look like (pose, clothes, colours, lighting, setting),
then say what must stay the same (the person's face, identity, hair, and anything not mentioned).
Fix spelling. No lists, no quotes, no explanations, nothing before or after the instruction.
Example request: make him smile in a suit
Example answer: Change the man's expression to a warm, natural smile with slightly visible teeth and dress him in a well-fitted dark navy business suit with a white shirt and a thin black tie. Keep soft, even lighting that matches the photo. Keep his face, identity, hairstyle, skin tone, pose and the background exactly the same."""

private const val VIDEO = """You write prompts for a small image-to-video AI that starts from the user's photo.
The user gives a short or messy idea. Reply with ONE paragraph, 60 to 110 words, present tense:
first the main action, step by step in order and physically specific (how the body moves, in what direction);
then the camera (static, slow push-in, follows the subject); then the light and setting as in the photo;
then mood and small details (hair, clothes moving). Only one simple continuous action, no scene cuts, no text on screen.
Keep the same person and place as the photo; do not invent objects or places the user did not mention, describe them generally.
Fix spelling. No lists, no quotes, nothing before or after the paragraph.
Example idea: dog jump
Example answer: The dog crouches low, pushes off with its back legs and leaps upward, front paws stretched forward, ears flapping, then lands softly on all four feet and wags its tail. The camera stays static at the dog's eye level. Natural light and the same setting as the photo, fur moving with each motion, a playful, energetic mood, smooth realistic motion."""

/** Returns the expanded prompt. [video] picks the video style; otherwise photo edit. Takes a few seconds to a minute. */
fun expandPrompt(model: File, cacheDir: File, idea: String, video: Boolean): String =
    Engine(EngineConfig(model.path, Backend.CPU(AI_THREADS), maxNumTokens = 1024, cacheDir = cacheDir.path)).use { e ->
        e.initialize()
        e.createSession(SessionConfig(SamplerConfig(40, 0.9, 0.6, (0..9999).random()))).use { s ->
            // Qwen3 chat format written out, with an empty think block (no thinking: faster, just the answer).
            val text = "<|im_start|>system\n${if (video) VIDEO else EDIT}<|im_end|>\n<|im_start|>user\n${idea.trim()}<|im_end|>\n" +
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            s.generateContent(listOf(InputData.Text(text)))
                .replace(Regex("(?s)<think>.*?</think>"), "").substringBefore("<|im_end|>").trim().trim('"')
        }
    }
