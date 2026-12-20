import os
import gradio as gr
import spaces
import torch
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline

MODEL_ID = "timbrooks/instruct-pix2pix"

# Model dimuat sekali saat Space start. ZeroGPU Spaces mengalokasikan GPU
# saat fungsi berdekorator @spaces.GPU dipanggil.
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
)
pipe.to("cuda")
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
        "Make the person pose for a professional formal ID portrait: torso facing straight toward the camera, "
        "back upright, shoulders level and symmetrical, neck straight, head upright (not tilted), chin neutral, "
        "face looking directly at the camera. Keep natural body proportions."
    ),
}

BACKGROUNDS = {
    "Merah": "a clean, perfectly solid red studio background",
    "Biru": "a clean, perfectly solid blue studio background",
    "Putih": "a clean, perfectly solid white studio background",
    "Abu-abu": "a clean, perfectly solid light gray studio background",
}

def resize_for_model(image: Image.Image, max_side: int = 768) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    # Diffusion models work best with dimensions divisible by 8.
    w = max(256, (image.width // 8) * 8)
    h = max(256, (image.height // 8) * 8)
    return image.resize((w, h), Image.Resampling.LANCZOS)

@spaces.GPU
def make_formal_photo(image, clothing, pose, background, extra_notes):
    if image is None:
        raise gr.Error("Unggah foto terlebih dahulu.")
    source = resize_for_model(image)
    prompt = (
        "Edit this exact photograph into a realistic professional studio ID portrait. "
        "Preserve the same person's identity, facial geometry, eye shape, nose, lips, ears, skin tone, "
        "natural skin texture, hairline and hairstyle as closely as possible. Keep the person recognizable. "
        + CLOTHING[clothing] + " "
        + POSE[pose] + " "
        + "Use " + BACKGROUNDS[background] + ". "
        "Soft even studio lighting, natural realistic anatomy, sharp eyes, realistic hair edges, "
        "head and upper chest visible, no text, no watermark, no extra people. "
        "Do not beautify or redesign the face."
    )
    if extra_notes and extra_notes.strip():
        prompt += " Additional instructions: " + extra_notes.strip()[:300]

    try:
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                image=source,
                num_inference_steps=20,
                image_guidance_scale=1.6,
                guidance_scale=7.0,
            ).images[0]
        return result
    except Exception as exc:
        raise gr.Error(
            "AI gagal memproses foto. Coba lagi setelah Space siap dan kuota tersedia. "
            "Detail: " + str(exc)[:350]
        )

with gr.Blocks(title="Ardi's Studio Pro AI — Formal Photo") as demo:
    gr.Markdown(
        "# 📸 Ardi's Studio Pro AI\n"
        "### Prototipe AI foto formal — eksperimen gratis dengan kuota terbatas\n"
        "**Penting:** AI generatif dapat mengubah detail wajah atau pose. Periksa hasil sebelum digunakan untuk dokumen resmi. "
        "Foto dikirim ke runtime Space untuk diproses."
    )
    with gr.Row():
        with gr.Column():
            source = gr.Image(type="pil", label="Unggah foto asli")
            clothing = gr.Dropdown(
                choices=list(CLOTHING.keys()), value="Tetap baju asli", label="Pilihan pakaian"
            )
            pose = gr.Dropdown(
                choices=list(POSE.keys()), value="Pose pas foto tegap", label="Posisi badan"
            )
            background = gr.Dropdown(
                choices=list(BACKGROUNDS.keys()), value="Merah", label="Background"
            )
            extra = gr.Textbox(
                label="Instruksi tambahan (opsional)",
                placeholder="Contoh: crop kepala hingga dada atas",
                lines=2,
                max_lines=3,
            )
            run = gr.Button("Buat Foto Formal dengan AI", variant="primary")
        with gr.Column():
            output = gr.Image(type="pil", label="Hasil AI", interactive=False)
            gr.Markdown(
                "Jika wajah, tangan, rambut, atau pakaian berubah tidak wajar, jangan gunakan hasil itu. "
                "Model ini adalah prototipe generatif dan tidak menjamin identitas 100%."
            )
    run.click(
        fn=make_formal_photo,
        inputs=[source, clothing, pose, background, extra],
        outputs=output,
    )

if __name__ == "__main__":
    demo.queue(max_size=4).launch()
