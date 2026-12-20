import gradio as gr
import spaces
import torch
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline

MODEL_ID = "timbrooks/instruct-pix2pix"

# ZeroGPU: load weights on CPU at startup. Move the pipeline to CUDA only
# while a function decorated with @spaces.GPU is running.
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
)
pipe.set_progress_bar_config(disable=True)

CLOTHING = {
    "Tetap baju asli": "Keep the person's original clothing exactly as much as possible. Do not change the outfit.",
    "Kemeja putih": "Change the clothing to a neat plain white formal collared shirt. Keep the person's face and identity unchanged.",
    "Kemeja hitam": "Change the clothing to a neat plain black formal collared shirt. Keep the person's face and identity unchanged.",
    "Jas hitam + kemeja putih": "Dress the person in a realistic black formal business suit jacket, crisp white shirt and simple black tie. Keep the person's face and identity unchanged.",
}

POSE = {
    "Pertahankan pose asli": "Keep the original body pose and camera angle.",
    "Pose pas foto tegap": (
        "Create a formal front-facing ID-photo pose. Align the torso squarely toward the camera, "
        "make the left and right shoulders level, keep the back and neck upright, remove head tilt, "
        "keep the chin neutral, and make the eyes look directly into the camera. "
        "Reconstruct clothing and visible upper-body areas naturally where needed. "
        "Do not preserve a tilted shoulder line or three-quarter body angle from the source. "
        "Keep realistic anatomy and natural body proportions."
    ),
}

BACKGROUNDS = {
    "Merah": "a perfectly solid studio red background",
    "Biru": "a perfectly solid studio blue background",
    "Putih": "a perfectly solid studio white background",
    "Abu-abu": "a perfectly solid light gray studio background",
}


def resize_for_model(image: Image.Image, max_side: int = 768) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    width = max(256, (image.width // 8) * 8)
    height = max(256, (image.height // 8) * 8)
    return image.resize((width, height), Image.Resampling.LANCZOS)


@spaces.GPU(duration=60)
def make_formal_photo(image, clothing, pose, background, extra_notes):
    if image is None:
        raise gr.Error("Unggah foto terlebih dahulu.")

    source = resize_for_model(image)
    prompt = (
        "Carefully edit this photograph into a realistic professional formal identity portrait. "
        "Preserve the same person's identity and recognizable facial features: face shape, eyes, nose, "
        "lips, ears, jawline, skin tone, natural skin texture, hairline and hairstyle. "
        "Do not invent a different person or beautify the face. "
        + CLOTHING[clothing] + " "
        + POSE[pose] + " "
        + "Use " + BACKGROUNDS[background] + ". "
        "Centered composition, head and upper chest visible, both shoulders visible, "
        "soft even studio lighting, realistic fabric, natural anatomy, sharp eyes, "
        "clean hair edges, no text, no watermark, no extra people."
    )
    if extra_notes and extra_notes.strip():
        prompt += " Additional instructions: " + extra_notes.strip()[:300]

    negative_prompt = (
        "different person, changed identity, face distortion, asymmetrical eyes, "
        "tilted head, slanted shoulders, twisted torso, deformed anatomy, extra arms, "
        "extra fingers, blurry face, plastic skin, cartoon, illustration, text, watermark"
    )

    try:
        pipe.to("cuda")
        with torch.inference_mode():
            generated = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=source,
                num_inference_steps=20,
                image_guidance_scale=1.6,
                guidance_scale=6.5,
            ).images[0]
        return generated
    except Exception as exc:
        raise gr.Error(
            "AI gagal memproses foto. Pastikan Space sudah siap dan kuota GPU tersedia. "
            "Detail: " + str(exc)[:300]
        )
    finally:
        # Release ZeroGPU allocation after each request.
        try:
            pipe.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


with gr.Blocks(title="Ardi's Studio Pro AI — Formal Photo") as demo:
    gr.Markdown(
        "# 📸 Ardi's Studio Pro AI\n"
        "### AI foto formal — prototipe generatif dengan kuota GPU terbatas\n"
        "**Catatan:** AI dapat mengubah detail wajah, tangan, rambut, atau pakaian. "
        "Periksa hasil berdampingan dengan foto asli sebelum digunakan untuk dokumen resmi. "
        "Foto dikirim ke runtime Hugging Face Space untuk diproses."
    )
    with gr.Row():
        with gr.Column():
            source = gr.Image(type="pil", label="Unggah foto asli")
            clothing = gr.Dropdown(
                choices=list(CLOTHING.keys()), value="Jas hitam + kemeja putih",
                label="Pilihan pakaian"
            )
            pose = gr.Dropdown(
                choices=list(POSE.keys()), value="Pose pas foto tegap",
                label="Posisi badan"
            )
            background = gr.Dropdown(
                choices=list(BACKGROUNDS.keys()), value="Merah",
                label="Background"
            )
            extra = gr.Textbox(
                label="Instruksi tambahan (opsional)",
                placeholder="Contoh: crop kepala hingga dada atas",
                lines=2,
                max_lines=3,
            )
            run = gr.Button("Buat Foto Formal Tegak dengan AI", variant="primary")
        with gr.Column():
            output = gr.Image(type="pil", label="Hasil AI", interactive=False)
            gr.Markdown(
                "Model InstructPix2Pix mengikuti instruksi secara generatif, bukan kontrol pose presisi. "
                "Jika wajah atau anatomi berubah tidak wajar, jangan gunakan hasil tersebut."
            )

    run.click(
        fn=make_formal_photo,
        inputs=[source, clothing, pose, background, extra],
        outputs=output,
        api_name="make_formal_photo",
    )

if __name__ == "__main__":
    demo.queue(max_size=1).launch()
