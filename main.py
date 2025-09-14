"""
Main interface for the Financial Q&A System with Agent Capabilities
"""

import os
import json
import argparse
from typing import Dict, List, Any
from sec_downloader import SECDownloader
from text_processor import TextProcessor
from vector_store import VectorStore
from agent import FinancialAgent
import config

class FinancialQASystem:
    def __init__(self, openai_api_key: str = None):
        self.downloader = SECDownloader()
        self.processor = TextProcessor()
        self.vector_store = VectorStore()
        self.agent = FinancialAgent(self.vector_store, openai_api_key)
        self.setup_complete = False
        
    def setup_system(self):
        """Setup the complete system: download, process, and index"""
        print("=== Financial Q&A System Setup ===")
        
        # Check if data already exists (look for .htm files specifically)
        data_exists = False
        for company in config.COMPANY_CIKS.keys():
            company_dir = os.path.join("data", company)
            if os.path.exists(company_dir):
                # Check for actual .htm files, not just .gitkeep
                htm_files = [f for f in os.listdir(company_dir) if f.endswith('.htm')]
                if htm_files:
                    data_exists = True
                    break
        
        if not data_exists:
            # Step 1: Download filings
            print("\n1. Downloading SEC filings...")
            filings = self.downloader.download_all_filings()
            
            if not any(filings.values()):
                print("No filings downloaded. Please check your internet connection and SEC server status.")
                return False
        else:
            print("\n1. Using existing data files...")
        
        # Step 2: Process filings into chunks
        print("\n2. Processing filings into chunks...")
        all_chunks = self.processor.process_all_filings("data")
        
        if not all_chunks:
            print("No chunks created. Please check the filing files.")
            return False
        
        # Step 3: Build vector index
        print("\n3. Building vector index...")
        self.vector_store.build_index(all_chunks)
        
        # Step 4: Save index for future use
        print("\n4. Saving index...")
        self.vector_store.save_index("financial_index")
        
        self.setup_complete = True
        print("\n✅ System setup complete!")
        return True
    
    def load_system(self):
        """Load pre-built system from saved index or auto-setup"""
        try:
            if os.path.exists("financial_index.index") and os.path.exists("financial_index.chunks"):
                print("Loading pre-built system...")
                self.vector_store.load_index("financial_index")
                self.setup_complete = True
                print("✅ System loaded successfully!")
                return True
            else:
                print("No pre-built system found. Running automatic setup...")
                return self.setup_system()
        except Exception as e:
            print(f"Error loading system: {e}")
            print("Running automatic setup...")
            return self.setup_system()
    
    def answer_query(self, query: str) -> Dict[str, Any]:
        """Answer a financial query using agent capabilities"""
        if not self.setup_complete:
            print("System not set up. Please run setup first.")
            return {"error": "System not initialized"}
        
        return self.agent.answer_query(query)
    
    def run_sample_queries(self):
        """Run the 5 required query types"""
        sample_queries = [
            # Simple queries
            "What was NVIDIA's total revenue in fiscal year 2024?",
            "What percentage of Google's 2023 revenue came from advertising?",
            
            # Comparative queries (require agent decomposition)
            "How much did Microsoft's cloud revenue grow from 2022 to 2023?",
            "Which of the three companies had the highest gross margin in 2023?",
            
            # Complex multi-step queries
            "Compare the R&D spending as a percentage of revenue across all three companies in 2023",
            "How did each company's operating margin change from 2022 to 2024?",
            "What are the main AI risks mentioned by each company and how do they differ?"
        ]
        
        results = []
        
        print("=== Running Sample Queries ===")
        for i, query in enumerate(sample_queries, 1):
            print(f"\n--- Query {i}: {query} ---")
            result = self.answer_query(query)
            results.append(result)
            
            print(f"Answer: {result['answer']}")
            print(f"Sub-queries: {result['sub_queries']}")
            print(f"Sources: {len(result['sources'])} chunks")
        
        # Save results
        with open('sample_query_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Sample queries completed. Results saved to sample_query_results.json")
        return results
    
    def interactive_mode(self):
        """Interactive query mode"""
        print("=== Interactive Financial Q&A ===")
        print("Ask questions about Google, Microsoft, and NVIDIA financial data.")
        print("Type 'quit' to exit.\n")
        
        while True:
            query = input("Query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            print("\nProcessing...")
            result = self.answer_query(query)
            
            # Output in JSON format as requested
            print(f"\n{json.dumps(result, indent=2)}")
            print("-" * 50)

def main():
    parser = argparse.ArgumentParser(description='Financial Q&A System with Agent Capabilities')
    parser.add_argument('--mode', choices=['setup', 'sample', 'interactive'], 
                       default='interactive', help='Mode to run')
    parser.add_argument('--openai-key', help='OpenAI API key for LLM synthesis')
    
    args = parser.parse_args()
    
    # Initialize system
    system = FinancialQASystem(args.openai_key)
    
    if args.mode == 'setup':
        # Setup mode: download, process, and index
        success = system.setup_system()
        if success:
            print("\nSystem ready! You can now run sample or interactive mode.")
        else:
            print("\nSetup failed. Please check the errors above.")
    
    elif args.mode == 'sample':
        # Sample mode: run predefined queries
        if system.load_system():
            system.run_sample_queries()
        else:
            print("Please run setup mode first: python main.py --mode setup")
    
    elif args.mode == 'interactive':
        # Interactive mode: ask questions
        if system.load_system():
            system.interactive_mode()
        else:
            print("Please run setup mode first: python main.py --mode setup")

if __name__ == "__main__":
    main()
