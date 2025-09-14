"""
Text extraction and chunking pipeline for 10-K filings
"""

import os
import re
from typing import List, Dict, Tuple
from bs4 import BeautifulSoup
import config
import json


class TextProcessor:
    def __init__(self):
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
    
    def extract_text_from_html(self, filepath: str) -> str:
        """Extract text from HTML 10-K filing"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            soup = BeautifulSoup(content, 'html.parser')
            
            
            for script in soup(["script", "style"]):
                script.decompose()
            
            
            text = soup.get_text()
            
            
            text = self.clean_text(text)
            
            return text
            
        except Exception as e:
            print(f"Error extracting text from {filepath}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        
        text = re.sub(r'\s+', ' ', text)
        
        
        text = re.sub(r'Page \d+ of \d+', '', text)
        text = re.sub(r'Table of Contents', '', text)
        
        
        text = re.sub(r'UNITED STATES\s+SECURITIES AND EXCHANGE COMMISSION\s+Washington, D\.C\. 20549', '', text)
        text = re.sub(r'FORM 10-K\s+\(Mark One\)', '', text)
        
        
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        return text.strip()
    
    def split_into_sections(self, text: str) -> Dict[str, str]:
        """Split 10-K into major sections"""
        sections = {}
        
        
        section_patterns = {
            'item1': r'ITEM 1\.?\s*BUSINESS',
            'item1a': r'ITEM 1A\.?\s*RISK FACTORS',
            'item2': r'ITEM 2\.?\s*PROPERTIES',
            'item3': r'ITEM 3\.?\s*LEGAL PROCEEDINGS',
            'item4': r'ITEM 4\.?\s*MINE SAFETY DISCLOSURES',
            'item5': r'ITEM 5\.?\s*MARKET FOR REGISTRANT\'S COMMON EQUITY',
            'item6': r'ITEM 6\.?\s*SELECTED FINANCIAL DATA',
            'item7': r'ITEM 7\.?\s*MANAGEMENT\'S DISCUSSION AND ANALYSIS',
            'item8': r'ITEM 8\.?\s*FINANCIAL STATEMENTS',
            'item9': r'ITEM 9\.?\s*CHANGES IN AND DISAGREEMENTS',
            'item10': r'ITEM 10\.?\s*DIRECTORS, EXECUTIVE OFFICERS',
            'item11': r'ITEM 11\.?\s*EXECUTIVE COMPENSATION',
            'item12': r'ITEM 12\.?\s*SECURITY OWNERSHIP',
            'item13': r'ITEM 13\.?\s*CERTAIN RELATIONSHIPS',
            'item14': r'ITEM 14\.?\s*PRINCIPAL ACCOUNTANT',
            'item15': r'ITEM 15\.?\s*EXHIBITS'
        }
        
        current_section = 'preliminary'
        current_text = []
        
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            
            section_found = False
            for section_name, pattern in section_patterns.items():
                if re.search(pattern, line, re.IGNORECASE):
                    
                    if current_text:
                        sections[current_section] = '\n'.join(current_text)
                    
                    
                    current_section = section_name
                    current_text = [line]
                    section_found = True
                    break
            
            if not section_found:
                current_text.append(line)
        
        
        if current_text:
            sections[current_section] = '\n'.join(current_text)
        
        return sections
    
    def create_chunks(self, text: str, metadata: Dict) -> List[Dict]:
        """Split text into overlapping chunks"""
        chunks = []
        
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                chunks.append({
                    'id': f"{metadata['company']}_{metadata['year']}_{chunk_id}",
                    'text': current_chunk.strip(),
                    'company': metadata['company'],
                    'year': metadata['year'],
                    'section': metadata.get('section', 'unknown'),
                    'chunk_id': chunk_id
                })
                chunk_id += 1
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk.split('.')[-self.chunk_overlap//50:]  # Rough overlap
                current_chunk = '. '.join(overlap_sentences) + '. ' + sentence
            else:
                current_chunk += ' ' + sentence if current_chunk else sentence
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append({
                'id': f"{metadata['company']}_{metadata['year']}_{chunk_id}",
                'text': current_chunk.strip(),
                'company': metadata['company'],
                'year': metadata['year'],
                'section': metadata.get('section', 'unknown'),
                'chunk_id': chunk_id
            })
        
        # Filter out very small chunks (less than 100 characters)
        filtered_chunks = [chunk for chunk in chunks if len(chunk['text']) >= 100]
        
        return filtered_chunks
    
    def process_filing(self, filepath: str) -> List[Dict]:
        """Process a single 10-K filing into chunks"""
        print(f"Processing {filepath}...")
        
        
        text = self.extract_text_from_html(filepath)
        if not text:
            return []
        
        
        filename = os.path.basename(filepath)
        company = filename.split('_')[0]
        year = filename.split('_')[1]
        
        
        sections = self.split_into_sections(text)
        
        all_chunks = []
        
        
        for section_name, section_text in sections.items():
            if len(section_text.strip()) < 100:
                continue
            
            metadata = {
                'company': company,
                'year': year,
                'section': section_name,
                'filepath': filepath
            }
            
            chunks = self.create_chunks(section_text, metadata)
            all_chunks.extend(chunks)
        
        print(f"Created {len(all_chunks)} chunks from {filepath}")
        return all_chunks
    
    def process_all_filings(self, data_dir: str) -> List[Dict]:
        """Process all 10-K filings in the data directory"""
        all_chunks = []
        
        for company in os.listdir(data_dir):
            company_dir = os.path.join(data_dir, company)
            if not os.path.isdir(company_dir):
                continue
            
            for filename in os.listdir(company_dir):
                if filename.endswith('.htm'):
                    filepath = os.path.join(company_dir, filename)
                    chunks = self.process_filing(filepath)
                    all_chunks.extend(chunks)
        
        print(f"Total chunks created: {len(all_chunks)}")
        return all_chunks

def main():
    """Test the text processor"""
    processor = TextProcessor()
    
    # Process all filings if they exist
    if os.path.exists('data'):
        chunks = processor.process_all_filings('data')
        print(f"Processed {len(chunks)} chunks")
        
        
        with open('chunks_sample.json', 'w') as f:
            json.dump(chunks[:5], f, indent=2)
        print("Sample chunks saved to chunks_sample.json")

if __name__ == "__main__":
    main()

