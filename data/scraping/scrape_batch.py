#!/usr/bin/env python3
"""
Batch scraper - easily scrape poems in ranges
Usage:
    python scrape_batch.py 0 50      # Scrape authors 0-50
    python scrape_batch.py 50 100    # Scrape authors 50-100
    python scrape_batch.py 100 150   # Scrape authors 100-150
"""

import sys
from scrape_poems import PoemScraper

def main():
    if len(sys.argv) != 3:
        print("Usage: python scrape_batch.py <start_index> <end_index>")
        print("\nExamples:")
        print("  python scrape_batch.py 0 50      # First 50 authors")
        print("  python scrape_batch.py 50 100    # Authors 50-100")
        print("  python scrape_batch.py 100 150   # Authors 100-150")
        sys.exit(1)

    try:
        start = int(sys.argv[1])
        end = int(sys.argv[2])
    except ValueError:
        print("Error: start_index and end_index must be integers")
        sys.exit(1)

    if start < 0 or end < 0:
        print("Error: indices must be non-negative")
        sys.exit(1)

    if start >= end:
        print("Error: start_index must be less than end_index")
        sys.exit(1)

    print("="*60)
    print(f"Poetry Scraper - Batch {start} to {end}")
    print("="*60)

    # Initialize scraper
    scraper = PoemScraper(headless=False)

    # Scrape the specified range
    scraper.scrape_all_poems(author_start=start, author_end=end)

    # Show statistics
    scraper.get_stats()

    # Individual author files are already saved in data/ directory
    # No need to save combined batch files
    batch_name = f"{start}-{end}"
    print(f"\n✓ Batch {batch_name} complete!")
    print(f"   Individual author files saved in data/csv/ and data/json/")

if __name__ == "__main__":
    main()
