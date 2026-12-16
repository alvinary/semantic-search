import argparse
import pathlib

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

def main():
    parser = argparse.ArgumentParser(description="Convert a PDF to Markdown.")
    parser.add_argument("input_path", type=pathlib.Path, help="Path to the input PDF")
    parser.add_argument("-o", "--output", dest="output_path", type=pathlib.Path)
    args = parser.parse_args()

    input_path = args.input_path
    output_path = args.output_path or input_path.with_suffix(".md")

    opts = PdfPipelineOptions(do_ocr=False)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )

    md_text = converter.convert(input_path).document.export_to_markdown()
    output_path.write_bytes(md_text.encode())


if __name__ == "__main__":
    main()