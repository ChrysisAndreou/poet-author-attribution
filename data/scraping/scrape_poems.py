"""
Web scraper for public-domain-poetry.com
Scrapes poems grouped by author from the top authors page
"""

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import pandas as pd
import time
import json
import re
from pathlib import Path
from typing import List, Dict

class PoemScraper:
    def __init__(self, headless=True):
        """Initialize the scraper with Chrome options"""
        options = webdriver.ChromeOptions()
        if headless:
            options.add_argument('--headless')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument('--disable-blink-features=AutomationControlled')
        options.add_argument('user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
        
        self.driver = webdriver.Chrome(options=options)
        self.driver.set_page_load_timeout(300)  # 5 minutes max for slow pages
        self.wait = WebDriverWait(self.driver, 20)  # Increased wait time
        self.base_url = "https://public-domain-poetry.com"
        self.poems_data = []
        
    def get_author_links(self) -> List[Dict[str, str]]:
        """Get all author links from the top authors page"""
        print("Fetching author links...")
        self.driver.get(f"{self.base_url}/topauthors.php")
        time.sleep(3)  # Give page time to fully load

        authors = []
        try:
            # Get all links on the page
            all_links = self.driver.find_elements(By.TAG_NAME, "a")

            for elem in all_links:
                author_url = elem.get_attribute('href')
                author_name = elem.text.strip()

                # Filter for author pages:
                # - URL contains the base domain
                # - URL doesn't end with .php (those are navigation links)
                # - URL isn't just the homepage
                # - No query parameters
                # - Has actual text
                # - URL path is just author slug (no slashes in the path after domain)
                if (author_url and author_name and
                    self.base_url in author_url and
                    not author_url.endswith('.php') and
                    not author_url.endswith('.com/') and
                    '?' not in author_url):

                    # Check that URL is author page (not poem page with /)
                    url_path = author_url.replace(self.base_url + '/', '')
                    # Author links should NOT have forward slashes (poems do)
                    if '/' not in url_path:
                        authors.append({
                            'name': author_name,
                            'url': author_url
                        })

            # Remove duplicates while preserving order
            seen = set()
            unique_authors = []
            for author in authors:
                # Use URL as unique key
                if author['url'] not in seen:
                    seen.add(author['url'])
                    unique_authors.append(author)

            authors = unique_authors
            print(f"Found {len(authors)} authors")

        except Exception as e:
            print(f"Error getting author links: {e}")

        return authors
    
    def get_poem_links_for_author(self, author_url: str) -> List[Dict[str, str]]:
        """Get all poem links for a specific author"""
        self.driver.get(author_url)
        time.sleep(2)

        # Scroll down to load all poems (some sites use lazy loading)
        print("    Scrolling to load all poems...")
        last_height = self.driver.execute_script("return document.body.scrollHeight")
        scroll_attempts = 0
        max_scrolls = 10  # Prevent infinite scrolling

        while scroll_attempts < max_scrolls:
            # Scroll down to bottom
            self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1)

            # Calculate new scroll height and compare with last scroll height
            new_height = self.driver.execute_script("return document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height
            scroll_attempts += 1

        # Scroll back to top
        self.driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(1)

        poems = []
        try:
            # Get all links on the author page
            all_links = self.driver.find_elements(By.TAG_NAME, "a")

            for elem in all_links:
                poem_url = elem.get_attribute('href')
                poem_title = elem.text.strip()

                # Filter for poem links:
                # - URL contains the base domain
                # - URL has a pattern like: author-slug/poem-title-ID
                # - Contains a dash followed by digits at the end (the poem ID)
                # - Doesn't end with .php
                # - Has actual text
                if (poem_url and poem_title and
                    self.base_url in poem_url and
                    not poem_url.endswith('.php') and
                    '/' in poem_url.split('.com/')[-1] and  # Has a path with /
                    any(char.isdigit() for char in poem_url)):  # Contains digits (poem ID)

                    # Additional check: make sure it's not just an author link
                    path = poem_url.split('.com/')[-1]
                    if path.count('/') == 1:  # Pattern: author/poem
                        poems.append({
                            'title': poem_title,
                            'url': poem_url
                        })

            # Remove duplicates while preserving order
            seen = set()
            unique_poems = []
            for poem in poems:
                if poem['url'] not in seen:
                    seen.add(poem['url'])
                    unique_poems.append(poem)

            poems = unique_poems

        except Exception as e:
            print(f"    Error getting poem links: {e}")

        return poems
    
    def scrape_poem_text(self, poem_url: str) -> str:
        """Scrape the text of a single poem"""
        self.driver.get(poem_url)
        time.sleep(1)

        try:
            # The poem text is contained in a <font class="t3a"> element
            poem_text = ""

            try:
                # Primary selector: font element with class t3a
                element = self.driver.find_element(By.CSS_SELECTOR, "font.t3a")
                poem_text = element.text.strip()
            except NoSuchElementException:
                # Fallback: try to find it by class name
                try:
                    element = self.driver.find_element(By.CLASS_NAME, "t3a")
                    poem_text = element.text.strip()
                except NoSuchElementException:
                    pass

            # If still no text found, return empty
            if not poem_text or len(poem_text) < 10:
                print(f"    Warning: Could not extract poem text from {poem_url}")
                return ""

            return poem_text

        except Exception as e:
            print(f"    Error scraping poem text: {e}")
            return ""

    def sanitize_filename(self, name: str) -> str:
        """Convert author name to safe filename"""
        # Remove special characters and replace spaces with underscores
        name = re.sub(r'[^\w\s-]', '', name)
        name = re.sub(r'[-\s]+', '_', name)
        return name.lower().strip('_')

    def save_author_data(self, author_name: str, poems_data: List[Dict]):
        """Save individual author's poems to CSV and JSON"""
        if not poems_data:
            return

        filename = self.sanitize_filename(author_name)

        # Save to CSV
        csv_path = Path('data/csv') / f'{filename}.csv'
        df = pd.DataFrame(poems_data)
        df.to_csv(csv_path, index=False, encoding='utf-8')

        # Save to JSON
        json_path = Path('data/json') / f'{filename}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(poems_data, f, indent=2, ensure_ascii=False)

        print(f"  ✓ Saved to: data/csv/{filename}.csv and data/json/{filename}.json")

    def scrape_all_poems(self, max_authors=None, max_poems_per_author=None, author_start=0, author_end=None):
        """
        Main scraping function

        Args:
            max_authors: Maximum number of authors to scrape (None for all) [DEPRECATED - use author_start/author_end]
            max_poems_per_author: Maximum poems per author (None for all)
            author_start: Starting index for authors (0-based, inclusive)
            author_end: Ending index for authors (exclusive). None means scrape to the end
        """
        try:
            # Get all authors
            authors = self.get_author_links()
            total_authors = len(authors)

            # Handle range selection
            if max_authors is not None and author_end is None:
                # Legacy support: max_authors takes precedence if author_end not specified
                author_end = author_start + max_authors

            # Apply range
            if author_end is None:
                authors = authors[author_start:]
                print(f"\nTotal authors available: {total_authors}")
                print(f"Scraping authors from index {author_start} to end ({len(authors)} authors)")
            else:
                authors = authors[author_start:author_end]
                print(f"\nTotal authors available: {total_authors}")
                print(f"Scraping authors from index {author_start} to {author_end} ({len(authors)} authors)")

            if not authors:
                print("No authors in the specified range!")
                return

            print(f"Starting scraping process...\n")

            for i, author in enumerate(authors, 1):
                actual_index = author_start + i - 1
                print(f"\n[{i}/{len(authors)}] (Global index: {actual_index}) Processing author: {author['name']}")

                # Get all poems for this author
                poems = self.get_poem_links_for_author(author['url'])

                if max_poems_per_author:
                    poems = poems[:max_poems_per_author]

                print(f"  Found {len(poems)} poems")

                # Store author's poems separately
                author_poems = []

                # Scrape each poem
                for j, poem in enumerate(poems, 1):
                    print(f"    Scraping poem {j}/{len(poems)}: {poem['title'][:50]}...")

                    poem_text = self.scrape_poem_text(poem['url'])

                    if poem_text:
                        poem_data = {
                            'Author': author['name'],
                            'Title': poem['title'],
                            'Poem': poem_text,
                            'URL': poem['url']
                        }
                        author_poems.append(poem_data)
                        self.poems_data.append(poem_data)

                    # Be polite - add small delay between requests
                    time.sleep(0.2)

                # Save this author's data immediately
                if author_poems:
                    self.save_author_data(author['name'], author_poems)
                    print(f"  Completed {author['name']}: {len(author_poems)} poems scraped and saved")
                else:
                    print(f"  Completed {author['name']}: No poems scraped")

            print(f"\n✓ Scraping complete! Total poems collected: {len(self.poems_data)}")

        except Exception as e:
            print(f"Error in main scraping loop: {e}")

        finally:
            self.driver.quit()
    
    def save_to_csv(self, filename='poems_dataset.csv'):
        """Save scraped poems to CSV file"""
        if self.poems_data:
            df = pd.DataFrame(self.poems_data)
            df.to_csv(filename, index=False, encoding='utf-8')
            print(f"\n✓ Saved {len(df)} poems to {filename}")
            return df
        else:
            print("No data to save")
            return None
    
    def save_to_json(self, filename='poems_dataset.json'):
        """Save scraped poems to JSON file"""
        if self.poems_data:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.poems_data, f, indent=2, ensure_ascii=False)
            print(f"✓ Saved {len(self.poems_data)} poems to {filename}")
        else:
            print("No data to save")
    
    def get_stats(self):
        """Print statistics about scraped data"""
        if self.poems_data:
            df = pd.DataFrame(self.poems_data)
            print("\n" + "="*60)
            print("SCRAPING STATISTICS")
            print("="*60)
            print(f"Total poems: {len(df)}")
            print(f"Total authors: {df['Author'].nunique()}")
            print(f"\nPoems per author:")
            print(df['Author'].value_counts().head(10))
            print("="*60)
        else:
            print("No data available")


def main():
    """Main execution function"""
    print("Starting Poetry Scraper...")
    print("="*60)

    # Initialize scraper
    scraper = PoemScraper(headless=False)  # Set to True to run without browser window

    # Scrape poems in batches
    # Default: scrape first 50 authors (index 0-50)
    # To scrape different ranges, modify author_start and author_end:
    #   Batch 1: scraper.scrape_all_poems(author_start=0, author_end=50)
    #   Batch 2: scraper.scrape_all_poems(author_start=50, author_end=100)
    #   Batch 3: scraper.scrape_all_poems(author_start=100, author_end=150)
    #   etc.

    scraper.scrape_all_poems(author_start=0, author_end=50)

    # Show statistics
    scraper.get_stats()

    # Save data with batch number in filename
    batch_name = "0-50"  # Update this for each batch
    scraper.save_to_csv(f'poems_scraped_{batch_name}.csv')
    scraper.save_to_json(f'poems_scraped_{batch_name}.json')

    print("\n✓ All done!")


if __name__ == "__main__":
    main()
