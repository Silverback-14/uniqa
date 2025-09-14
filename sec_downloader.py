"""
SEC EDGAR 10-K Filing Downloader
Downloads 10-K filings for Google, Microsoft, and NVIDIA from 2022-2024
"""

import requests
import os
import time
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import re
from typing import Dict, List, Tuple
from tqdm import tqdm
import config

class SECDownloader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Financial Q&A System (contact@example.com)',
            'Accept-Encoding': 'gzip, deflate',
            'Host': 'www.sec.gov'
        })
        
        
        os.makedirs(data_dir, exist_ok=True)
        for company in config.COMPANY_CIKS.keys():
            os.makedirs(os.path.join(data_dir, company), exist_ok=True)
    
    def get_filing_urls(self, cik: str, company: str) -> Dict[str, str]:
        """Get 10-K filing URLs for a company across specified years"""
        filing_urls = {}
        
        
        url = f"https://www.sec.gov/cgi-bin/browse-edgar?CIK={cik}&type=10-K&count=10"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find all 10-K filing rows
            filing_rows = soup.find_all('tr')
            
            for row in filing_rows:
                cells = row.find_all('td')
                if len(cells) >= 4:
                    filing_date = cells[3].get_text(strip=True)
                    try:
                        year = int(filing_date.split('-')[0])
                        
                        if year in config.YEARS:
                            
                            filing_link = cells[1].find('a')
                            if filing_link:
                                filing_url = urljoin("https://www.sec.gov", filing_link['href'])
                                
                                
                                doc_url = self.get_document_url(filing_url)
                                if doc_url:
                                    filing_urls[f"{year}"] = doc_url
                                    print(f"Found {company} 10-K for {year}: {doc_url}")
                    except ValueError:
                        
                        continue
            
            time.sleep(0.1)
            
        except Exception as e:
            print(f"Error getting filing URLs for {company}: {e}")
        
        return filing_urls
    
    def get_document_url(self, filing_url: str) -> str:
        """Get the actual document URL from the filing page"""
        try:
            response = self.session.get(filing_url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for the main 10-K document
            links = soup.find_all('a', href=True)
            for link in links:
                href = link['href']
                if href.endswith('.htm') and '10-k' in href.lower():
                    return urljoin("https://www.sec.gov", href)
            
            # Fallback: look for any .htm file
            for link in links:
                href = link['href']
                if href.endswith('.htm'):
                    return urljoin("https://www.sec.gov", href)
                    
        except Exception as e:
            print(f"Error getting document URL from {filing_url}: {e}")
        
        return None
    
    def download_filing(self, url: str, filepath: str) -> bool:
        """Download a filing and save to file"""
        try:
            response = self.session.get(url)
            response.raise_for_status()
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(response.text)
            
            return True
            
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            return False
    
    def download_all_filings(self) -> Dict[str, Dict[str, str]]:
        """Download all 10-K filings for all companies and years"""
        all_filings = {}
        
        print("Starting SEC filing download...")
        
        for company, cik in config.COMPANY_CIKS.items():
            print(f"\nProcessing {company} (CIK: {cik})...")
            filing_urls = self.get_filing_urls(cik, company)
            all_filings[company] = {}
            
            for year, url in filing_urls.items():
                filename = f"{company}_{year}_10K.htm"
                filepath = os.path.join(self.data_dir, company, filename)
                
                if not os.path.exists(filepath):
                    print(f"Downloading {filename}...")
                    if self.download_filing(url, filepath):
                        all_filings[company][year] = filepath
                        time.sleep(0.1)  # Be respectful to SEC servers
                    else:
                        print(f"Failed to download {filename}")
                else:
                    print(f"{filename} already exists, skipping...")
                    all_filings[company][year] = filepath
        
        return all_filings

def main():
    """Main function to download all filings"""
    downloader = SECDownloader()
    filings = downloader.download_all_filings()
    
    print("\nDownload Summary:")
    for company, years in filings.items():
        print(f"{company}: {len(years)} filings")
        for year, path in years.items():
            print(f"  {year}: {path}")

if __name__ == "__main__":
    main()

