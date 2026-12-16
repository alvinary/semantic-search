from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

TARGET_DIR = Path("./sources")
SCRIPT_PATH = Path("prepare_index.py")

opts = PdfPipelineOptions(do_ocr=False)
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)

for pdf_path in sorted(TARGET_DIR.glob("*.pdf")):
    print(pdf_path)
    md_path = pdf_path.with_suffix(".md")
    if md_path.exists():
        print(f"Skipping (already exists): {md_path.name}")
    else:
        print(f"Processing: {pdf_path.name}")
        input_path = pdf_path
        output_path = input_path.with_suffix(".md")

        md_text = converter.convert(input_path).document.export_to_markdown()
        output_path.write_bytes(md_text.encode())