#!/usr/bin/env python3
"""
Helper script to read and display structured results from analyze_pdf.py

This demonstrates how to access the organized content from the pipeline output.
"""

import json
from pathlib import Path


def display_page_summary(page_result):
    """Display a summary of a single page's extracted content."""
    print(f"\n{'='*80}")
    print(f"PAGE {page_result['page']}")
    print(f"{'='*80}")

    sc = page_result.get('structured_content', {})

    # Display titles
    if sc.get('titles'):
        print("\n📌 TITLES:")
        for title in sc['titles']:
            print(f"   {title['text']}")

    # Display section headers
    if sc.get('section_headers'):
        print("\n📋 SECTION HEADERS:")
        for header in sc['section_headers']:
            print(f"   {header['text']}")

    # Display text blocks (first 3)
    if sc.get('text_blocks'):
        print(f"\n📝 TEXT BLOCKS ({len(sc['text_blocks'])} total):")
        for text_block in sc['text_blocks'][:3]:
            preview = text_block['text'][:150].replace('\n', ' ')
            print(f"   {preview}...")

    # Display tables
    if sc.get('tables'):
        print(f"\n📊 TABLES ({len(sc['tables'])} found):")
        for table in sc['tables']:
            preview = table['text'][:100].replace('\n', ' ')
            print(f"   {preview}...")

    # Display pictures with VLM descriptions
    if sc.get('pictures'):
        print(f"\n🖼️  PICTURES ({len(sc['pictures'])} found):")
        for pic in sc['pictures']:
            print(f"   ID: {pic['id']}")
            if pic.get('vlm_description'):
                desc = pic['vlm_description'][:200].replace('\n', ' ')
                print(f"      VLM Description: {desc}...")
                print(f"      Saved to: {pic.get('saved_image_path')}")
            else:
                ocr = pic.get('ocr_text', '')[:100].replace('\n', ' ')
                print(f"      OCR text: {ocr}")

    # Display captions
    if sc.get('captions'):
        print(f"\n💬 CAPTIONS ({len(sc['captions'])} found):")
        for caption in sc['captions']:
            preview = caption['text'][:150].replace('\n', ' ')
            print(f"   {preview}...")

    # Display formulas
    if sc.get('formulas'):
        print(f"\n🔢 FORMULAS ({len(sc['formulas'])} found):")
        for formula in sc['formulas']:
            print(f"   {formula['text']}")

    # Display lists
    if sc.get('lists'):
        print(f"\n📃 LIST ITEMS ({len(sc['lists'])} found):")
        for item in sc['lists'][:5]:  # Show first 5
            preview = item['text'][:100].replace('\n', ' ')
            print(f"   • {preview}")


def display_pdf_summary(pdf_summary_path):
    """Display summary for entire PDF."""
    with open(pdf_summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    print(f"\n{'='*80}")
    print(f"PDF SUMMARY: {summary['pdf_name']}")
    print(f"{'='*80}")
    print(f"Total pages: {summary['total_pages']}")
    print(f"Processing time: {summary['processing_time_seconds']}s")

    cs = summary.get('content_summary', {})

    print(f"\n📊 CONTENT OVERVIEW:")
    print(f"   Titles: {cs.get('total_titles', 0)}")
    print(f"   Section Headers: {cs.get('total_section_headers', 0)}")
    print(f"   Text Blocks: {cs.get('total_text_blocks', 0)}")
    print(f"   Tables: {cs.get('total_tables', 0)}")
    print(f"   Pictures: {cs.get('total_pictures', 0)}")
    print(f"   Captions: {cs.get('total_captions', 0)}")
    print(f"   Formulas: {cs.get('total_formulas', 0)}")
    print(f"   List Items: {cs.get('total_lists', 0)}")

    # Show all titles in document
    if cs.get('titles'):
        print(f"\n📌 ALL TITLES IN DOCUMENT:")
        for title_info in cs['titles']:
            print(f"   Page {title_info['page']}: {title_info['text']}")

    # Show all section headers
    if cs.get('section_headers'):
        print(f"\n📋 ALL SECTION HEADERS:")
        for header_info in cs['section_headers']:
            print(f"   Page {header_info['page']}: {header_info['text']}")

    # Show all pictures with VLM descriptions
    if cs.get('pictures_with_descriptions'):
        print(f"\n🖼️  PICTURES WITH AI DESCRIPTIONS:")
        for pic_info in cs['pictures_with_descriptions']:
            print(f"   Page {pic_info['page']}:")
            print(f"      {pic_info['description']}")
            print(f"      File: {pic_info['saved_path']}")


def main():
    """Main entry point."""
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python read_results.py <path_to_processing_summary.json>")
        print("\nExample:")
        print("  python read_results.py output_2/example_pharma/processing_summary.json")
        print("  python read_results.py output_2/soa_1/processing_summary.json")
        return

    summary_path = Path(sys.argv[1])

    if not summary_path.exists():
        print(f"Error: File not found: {summary_path}")
        return

    with open(summary_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Display PDF-level summary
    display_pdf_summary(summary_path)

    # Ask if user wants to see page-by-page details
    print(f"\n{'='*80}")
    response = input("\nShow page-by-page details? (y/n): ").lower()

    if response == 'y':
        for page_result in data.get('page_results', []):
            display_page_summary(page_result)
            input("\nPress Enter to continue to next page...")


if __name__ == "__main__":
    main()

