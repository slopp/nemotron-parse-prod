#!/usr/bin/env python3
"""
PDF Analysis Pipeline using NVIDIA Build Endpoints

This script:
1. Converts PDFs to images
2. Extracts structured data using Nemotron Parse via NVIDIA Build API
3. Generates descriptions for extracted images using Nemotron Nano VLM
4. Saves organized results to output_2 directory
"""

import os
import json
import time
import base64
import mimetypes
from pathlib import Path
from typing import Dict, List, Any
import pymupdf
from PIL import Image
import requests
from datetime import datetime, timezone

# ============================================================================
# CONFIGURATION
# ============================================================================

NVIDIA_API_KEY = os.environ.get(
    "NVIDIA_API_KEY",
    "$API_KEY_REQUIRED_IF_EXECUTING_OUTSIDE_NGC"
)
NVAI_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DPI = 300
OUTPUT_FORMAT = "PNG"
OUTPUT_BASE_DIR = Path("output_2")

# Input PDFs
INPUT_PDFS = [
    Path("data/example_pharma.pdf"),
    Path("data/tables/soa_1.pdf")
]


# ============================================================================
# NEMOTRON PARSE FUNCTIONS
# ============================================================================

def read_image_as_base64(path):
    """Read image file and encode as base64."""
    with open(path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("ascii")
    mime, _ = mimetypes.guess_type(path)
    if mime is None:
        mime = "image/jpeg"
    return b64, mime


def call_nemotron_parse(image_path: str, task_id: int = 0) -> Dict:
    """
    Call Nemotron Parse API to extract structured data from an image.

    Args:
        image_path: Path to the image file
        task_id: 0=markdown_bbox, 1=markdown_no_bbox, 2=detection_only

    Returns:
        Dict containing the parsed response
    """
    tools = ["markdown_bbox", "markdown_no_bbox", "detection_only"]
    tool_name = tools[task_id]

    b64_str, mime = read_image_as_base64(image_path)
    media_tag = f'<img src="data:{mime};base64,{b64_str}" />'
    content = media_tag
    tool_spec = [{"type": "function", "function": {"name": tool_name}}]

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    inputs = {
        "model": "nvidia/nemotron-parse",
        "messages": [{"role": "user", "content": content}],
        "tools": tool_spec,
        "tool_choice": {
            "type": "function",
            "function": {"name": tool_name}
        },
        "max_tokens": 4096,
    }

    try:
        response = requests.post(
            NVAI_URL,
            headers=headers,
            json=inputs,
            timeout=120
        )
        response.raise_for_status()
        return response.json()
    except requests.HTTPError:
        print(f"   ERROR: Nemotron Parse HTTP error: "
              f"{response.status_code}")
        print(f"   Response: {response.text}")
        return None
    except Exception as e:
        print(f"   ERROR: Nemotron Parse failed: {e}")
        return None


# ============================================================================
# NANO VLM FUNCTIONS
# ============================================================================

def encode_media_base64(media_file):
    """Encode media file to base64 string."""
    with open(media_file, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_nano_vlm(
    image_path: str,
    query: str = "Describe the scene in detail"
) -> str:
    """
    Call Nemotron Nano VLM API to generate description of an image.

    Args:
        image_path: Path to the image file
        query: Question to ask about the image

    Returns:
        String description from the VLM
    """
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    # Get file extension and mime type
    ext = os.path.splitext(image_path)[1][1:].lower()
    supported = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }

    if ext not in supported:
        print(f"   WARNING: Image format {ext} may not be supported")
        return None

    mime_type = supported[ext]

    # Encode image
    base64_data = encode_media_base64(image_path)

    # Build content
    content = [
        {"type": "text", "text": query},
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_data}"
            }
        }
    ]

    messages = [
        {"role": "system", "content": "/think"},
        {"role": "user", "content": content}
    ]

    payload = {
        "max_tokens": 4096,
        "temperature": 1,
        "top_p": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "messages": messages,
        "stream": False,
        "model": "nvidia/nemotron-nano-12b-v2-vl",
    }

    try:
        response = requests.post(
            NVAI_URL,
            headers=headers,
            json=payload,
            stream=False,
            timeout=120
        )
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content']
    except Exception as e:
        print(f"   ERROR: Nano VLM failed: {e}")
        return None


# ============================================================================
# PDF CONVERSION FUNCTIONS
# ============================================================================

def convert_pdf_to_images(pdf_path: Path, output_dir: Path) -> List[Path]:
    """
    Convert PDF to images using PyMuPDF.

    Args:
        pdf_path: Path to PDF file
        output_dir: Directory to save images

    Returns:
        List of paths to saved images
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_document = pymupdf.open(str(pdf_path))
    page_count = len(pdf_document)

    saved_paths = []
    pdf_name = pdf_path.stem
    zoom = DPI / 72
    mat = pymupdf.Matrix(zoom, zoom)

    for page_num in range(page_count):
        page = pdf_document.load_page(page_num)
        pix = page.get_pixmap(matrix=mat)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        output_path = output_dir / (
            f"{pdf_name}_page_{page_num+1}.{OUTPUT_FORMAT.lower()}"
        )
        image.save(output_path, OUTPUT_FORMAT)
        saved_paths.append(output_path)

    pdf_document.close()
    return saved_paths


# ============================================================================
# IMAGE EXTRACTION HELPERS
# ============================================================================

def extract_images_from_page(
    page_image: Image.Image,
    extracted_data: List[Dict],
    page_num: int,
    output_dir: Path
) -> List[Dict]:
    """
    Extract and save images detected in the structured data.

    Args:
        page_image: PIL Image of the page
        extracted_data: Structured data from Nemotron Parse
        page_num: Page number
        output_dir: Directory to save extracted images

    Returns:
        List of dicts with image info and VLM descriptions
    """
    image_extracts = []
    width, height = page_image.size

    # Parse the response to find images/figures
    # The response format depends on the tool used
    elements = []
    try:
        # Get the content from the response
        if isinstance(extracted_data, dict):
            if 'choices' in extracted_data:
                tool_calls = extracted_data['choices'][0]['message'].get(
                    'tool_calls',
                    []
                )
                if tool_calls:
                    args = json.loads(
                        tool_calls[0]['function']['arguments']
                    )
                    # Handle double-nested list structure [[{...}]]
                    if isinstance(args, list) and len(args) > 0:
                        if isinstance(args[0], list):
                            elements = args[0]  # Unwrap inner list
                        else:
                            elements = args
                    elif isinstance(args, dict):
                        elements = [args]
                    else:
                        elements = args if isinstance(args, list) else [args]
        else:
            elements = extracted_data

        # Look for picture elements
        picture_count = 0
        for element in elements:
            if isinstance(element, dict) and \
               element.get('type') == 'Picture':
                picture_count += 1
                bbox = element.get('bbox', {})

                # Validate bbox
                if not all(k in bbox for k in [
                    'xmin', 'ymin', 'xmax', 'ymax'
                ]):
                    continue
                if bbox['xmax'] <= bbox['xmin'] or \
                   bbox['ymax'] <= bbox['ymin']:
                    continue

                # Crop image
                crop_box = (
                    max(0, bbox['xmin'] * width),
                    max(0, bbox['ymin'] * height),
                    min(width, bbox['xmax'] * width),
                    min(height, bbox['ymax'] * height)
                )

                if crop_box[0] >= crop_box[2] or crop_box[1] >= crop_box[3]:
                    continue

                cropped_img = page_image.crop(crop_box)

                # Save cropped image
                img_filename = f"page_{page_num}_image_{picture_count}.png"
                img_path = output_dir / img_filename
                cropped_img.save(img_path)

                # Get VLM description
                print(f"      - Extracted image {picture_count}, "
                      "getting VLM description...")
                description = call_nano_vlm(str(img_path))

                image_extracts.append({
                    'image_id': picture_count,
                    'bbox': bbox,
                    'saved_path': str(img_path),
                    'vlm_description': description
                })

        if picture_count > 0:
            print(f"      - Extracted {picture_count} image(s) "
                  f"from page {page_num}")

    except Exception as e:
        print(f"      - ERROR extracting images: {e}")

    return image_extracts


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def process_pdf(pdf_path: Path) -> Dict[str, Any]:
    """
    Process a single PDF through the complete pipeline.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Dict containing all processing results
    """
    pdf_name = pdf_path.stem
    print(f"\n{'='*80}")
    print(f"PROCESSING: {pdf_path.name}")
    print(f"{'='*80}")

    # Create output directories
    pdf_output_dir = OUTPUT_BASE_DIR / pdf_name
    images_dir = pdf_output_dir / "converted_images"
    extracted_images_dir = pdf_output_dir / "extracted_images"
    json_dir = pdf_output_dir / "json_outputs"

    for d in [images_dir, extracted_images_dir, json_dir]:
        d.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # Step 1: Convert PDF to images
    print("\n[STEP 1] Converting PDF to images...")
    try:
        image_paths = convert_pdf_to_images(pdf_path, images_dir)
        print(f"   Converted {len(image_paths)} page(s)")
    except Exception as e:
        print(f"   ERROR: Failed to convert PDF: {e}")
        return {'error': str(e)}

    # Step 2: Process each page with Nemotron Parse
    print("\n[STEP 2] Extracting structured data from pages...")
    page_results = []

    for page_num, img_path in enumerate(image_paths, 1):
        print(f"\n   Page {page_num}/{len(image_paths)}: {img_path.name}")

        # Call Nemotron Parse
        print("      - Calling Nemotron Parse API...")
        parse_result = call_nemotron_parse(str(img_path), task_id=0)

        if parse_result is None:
            page_results.append({
                'page': page_num,
                'image_path': str(img_path),
                'status': 'failed',
                'error': 'Nemotron Parse API call failed'
            })
            continue

        # Extract text elements summary
        elements = []
        type_counts = {}
        try:
            msg = parse_result['choices'][0]['message']
            tool_calls = msg.get('tool_calls', [])
            if tool_calls:
                args_str = tool_calls[0]['function']['arguments']
                elements = json.loads(args_str)
                if isinstance(elements, list) and len(elements) > 0:
                    if isinstance(elements[0], list):
                        elements = elements[0]
                else:
                    if not isinstance(elements, list):
                        elements = [elements]

                # Count element types
                for elem in elements:
                    if isinstance(elem, dict):
                        elem_type = elem.get('type', 'unknown')
                        type_counts[elem_type] = (
                            type_counts.get(elem_type, 0) + 1
                        )

                print(f"      - Extracted {len(elements)} element(s): "
                      f"{type_counts}")

                # Show preview of text elements
                text_preview = []
                for elem in elements[:3]:  # Show first 3 elements
                    if isinstance(elem, dict) and \
                       elem.get('type') in [
                           'Text', 'Title', 'Section-header'
                       ]:
                        text_content = elem.get('text', '')[:100]
                        if text_content:
                            elem_type = elem.get('type')
                            text_preview.append(
                                f"        [{elem_type}]: "
                                f"{text_content}..."
                            )

                if text_preview:
                    print("      - Text preview:")
                    for preview in text_preview:
                        print(preview)
            else:
                print("      - No elements extracted")

        except Exception as e:
            print(f"      - ERROR parsing response: {e}")

        # Step 3: Extract images and get VLM descriptions
        print("      - Checking for images in structured data...")
        page_image = Image.open(img_path)
        image_extracts = extract_images_from_page(
            page_image, parse_result, page_num, extracted_images_dir
        )

        if image_extracts:
            print("      - Image descriptions obtained:")
            for img_extract in image_extracts:
                desc = img_extract['vlm_description']
                preview = desc[:150] if desc else "N/A"
                print(f"        Image {img_extract['image_id']}: "
                      f"{preview}...")

        # Step 4: Create structured content output
        structured_content = {
            'titles': [],
            'section_headers': [],
            'text_blocks': [],
            'tables': [],
            'pictures': [],
            'captions': [],
            'formulas': [],
            'lists': [],
            'page_headers': [],
            'page_footers': [],
            'footnotes': [],
            'other': []
        }

        # Organize elements by type
        for idx, elem in enumerate(elements):
            if not isinstance(elem, dict):
                continue

            elem_type = elem.get('type', 'unknown')
            text_content = elem.get('text', '')
            bbox = elem.get('bbox', {})

            base_item = {
                'id': idx,
                'bbox': bbox,
                'text': text_content
            }

            # Categorize by type
            if elem_type == 'Title':
                structured_content['titles'].append(base_item)
            elif elem_type == 'Section-header':
                structured_content['section_headers'].append(base_item)
            elif elem_type == 'Text':
                structured_content['text_blocks'].append(base_item)
            elif elem_type == 'Table':
                structured_content['tables'].append(base_item)
            elif elem_type == 'Picture':
                # Find corresponding VLM description
                vlm_desc = None
                saved_path = None
                for img_extract in image_extracts:
                    # Match by bbox (rough comparison)
                    img_bbox = img_extract.get('bbox', {})
                    xmin_match = abs(
                        img_bbox.get('xmin', -1) - bbox.get('xmin', -2)
                    ) < 0.01
                    ymin_match = abs(
                        img_bbox.get('ymin', -1) - bbox.get('ymin', -2)
                    ) < 0.01

                    if xmin_match and ymin_match:
                        vlm_desc = img_extract.get('vlm_description')
                        saved_path = img_extract.get('saved_path')
                        break

                structured_content['pictures'].append({
                    'id': idx,
                    'bbox': bbox,
                    'ocr_text': text_content,
                    'vlm_description': vlm_desc,
                    'saved_image_path': saved_path
                })
            elif elem_type == 'Caption':
                structured_content['captions'].append(base_item)
            elif elem_type == 'Formula':
                structured_content['formulas'].append(base_item)
            elif elem_type == 'List-item':
                structured_content['lists'].append(base_item)
            elif elem_type == 'Page-header':
                structured_content['page_headers'].append(base_item)
            elif elem_type == 'Page-footer':
                structured_content['page_footers'].append(base_item)
            elif elem_type == 'Footnote':
                structured_content['footnotes'].append(base_item)
            else:
                structured_content['other'].append({
                    'id': idx,
                    'type': elem_type,
                    'bbox': bbox,
                    'text': text_content
                })

        # Save page results
        page_result = {
            'page': page_num,
            'image_path': str(img_path),
            'status': 'success',
            'element_count': len(elements),
            'element_types': type_counts,
            'structured_content': structured_content,
            'raw_parse_result': parse_result
        }
        page_results.append(page_result)

        # Save individual page JSON
        page_json_path = json_dir / f"page_{page_num}_results.json"
        with open(page_json_path, 'w', encoding='utf-8') as f:
            json.dump(page_result, f, indent=2)

    # Summary
    end_time = time.time()
    elapsed = end_time - start_time

    # Create document-level content summary
    content_summary = {
        'total_titles': 0,
        'total_section_headers': 0,
        'total_text_blocks': 0,
        'total_tables': 0,
        'total_pictures': 0,
        'total_captions': 0,
        'total_formulas': 0,
        'total_lists': 0,
        'titles': [],
        'section_headers': [],
        'pictures_with_descriptions': []
    }

    # Aggregate from all pages
    for pr in page_results:
        sc = pr.get('structured_content', {})
        content_summary['total_titles'] += len(sc.get('titles', []))
        content_summary['total_section_headers'] += len(
            sc.get('section_headers', [])
        )
        content_summary['total_text_blocks'] += len(
            sc.get('text_blocks', [])
        )
        content_summary['total_tables'] += len(sc.get('tables', []))
        content_summary['total_pictures'] += len(sc.get('pictures', []))
        content_summary['total_captions'] += len(sc.get('captions', []))
        content_summary['total_formulas'] += len(sc.get('formulas', []))
        content_summary['total_lists'] += len(sc.get('lists', []))

        # Collect all titles
        for title in sc.get('titles', []):
            content_summary['titles'].append({
                'page': pr['page'],
                'text': title['text'][:200]  # Limit length
            })

        # Collect all section headers
        for header in sc.get('section_headers', []):
            content_summary['section_headers'].append({
                'page': pr['page'],
                'text': header['text'][:200]
            })

        # Collect pictures with VLM descriptions
        for pic in sc.get('pictures', []):
            if pic.get('vlm_description'):
                desc_preview = pic['vlm_description'][:200]
                content_summary['pictures_with_descriptions'].append({
                    'page': pr['page'],
                    'description': desc_preview,
                    'saved_path': pic.get('saved_image_path')
                })

    summary = {
        'pdf_name': pdf_path.name,
        'pdf_path': str(pdf_path),
        'total_pages': len(image_paths),
        'processing_time_seconds': round(elapsed, 2),
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'output_directory': str(pdf_output_dir),
        'content_summary': content_summary,
        'page_results': page_results
    }

    # Save complete summary
    summary_path = pdf_output_dir / "processing_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f"\n[COMPLETE] Processed {len(image_paths)} page(s) "
          f"in {elapsed:.2f}s")
    print(f"   Results saved to: {pdf_output_dir}")

    # Print summary statistics
    total_elements = sum(pr.get('element_count', 0) for pr in page_results)
    total_images = sum(
        len(pr.get('extracted_images', [])) for pr in page_results
    )
    print("\n   Summary:")
    print(f"   - Total elements extracted: {total_elements}")
    print(f"   - Total images extracted: {total_images}")

    return summary


def main():
    """Main entry point for the PDF analysis pipeline."""
    print("=" * 80)
    print("PDF ANALYSIS PIPELINE - NVIDIA BUILD ENDPOINTS")
    print("=" * 80)
    print(f"Output directory: {OUTPUT_BASE_DIR}")
    print(f"PDFs to process: {len(INPUT_PDFS)}")

    # Create output directory
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    # Process each PDF
    all_results = []
    overall_start = time.time()

    for pdf_path in INPUT_PDFS:
        if not pdf_path.exists():
            print(f"\nWARNING: PDF not found: {pdf_path}")
            continue

        result = process_pdf(pdf_path)
        all_results.append(result)

    overall_end = time.time()
    overall_elapsed = overall_end - overall_start

    # Final summary
    print(f"\n{'='*80}")
    print("PIPELINE COMPLETE")
    print(f"{'='*80}")
    print(f"Total PDFs processed: {len(all_results)}")
    print(f"Total time: {overall_elapsed:.2f}s")
    print(f"Results saved to: {OUTPUT_BASE_DIR}")

    # Save overall summary
    final_summary_path = OUTPUT_BASE_DIR / "pipeline_summary.json"
    final_summary = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'total_pdfs': len(all_results),
        'total_time_seconds': round(overall_elapsed, 2),
        'pdf_results': all_results
    }
    with open(final_summary_path, 'w', encoding='utf-8') as f:
        json.dump(final_summary, f, indent=2)

    print(f"\nOverall summary saved to: {final_summary_path}")


if __name__ == "__main__":
    main()
