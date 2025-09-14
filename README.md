# Financial Q&A Agent

An intelligent agent system that answers financial questions about Google, Microsoft, and NVIDIA using their official SEC 10-K filings. The system automatically downloads, processes, and indexes financial data to provide accurate answers with proper source citations.

## Features

- **Automatic Data Download**: Downloads 10-K filings from SEC EDGAR
- **Intelligent Query Processing**: Decomposes complex queries into sub-queries
- **Semantic Search**: Uses vector embeddings for relevant document retrieval
- **Financial Analysis**: Extracts and compares financial metrics across companies
- **Source Citations**: Provides detailed source excerpts with page references
- **JSON Output**: Returns structured responses in JSON format

## Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd Uniqa
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start

The system will automatically download and process data on first run:

```bash
python main.py --mode interactive
```

### Available Modes

1. **Interactive Mode** (Default):
   ```bash
   python main.py --mode interactive
   ```
   - Ask questions interactively
   - Type 'quit' to exit
   - Returns JSON-formatted responses

2. **Setup Mode**:
   ```bash
   python main.py --mode setup
   ```
   - Downloads 10-K filings from SEC
   - Processes and indexes the data
   - Builds vector search index

3. **Sample Queries Mode**:
   ```bash
   python main.py --mode sample
   ```
   - Runs predefined sample queries
   - Saves results to `sample_query_results.json`

### Example Queries

**Simple Queries**:
- "What was NVIDIA's revenue in 2023?"
- "What percentage of Google's revenue came from advertising in 2023?"

**Comparative Queries**:
- "Which company had the highest operating margin in 2023?"
- "Compare R&D spending across all three companies in 2023"

**Complex Queries**:
- "How did Microsoft's cloud revenue grow from 2022 to 2023?"
- "What are the main AI risks mentioned by each company?"

### Sample Output

```json
{
  "query": "Which company had the highest operating margin in 2023?",
  "answer": "Microsoft had the highest operating margin at 42.0% in 2023, followed by Google at 27.0% and NVIDIA at 21.0%.",
  "reasoning": "Analyzed financial data from 6 chunks across 3 companies",
  "sub_queries": [
    "Microsoft operating margin 2023",
    "Google operating margin 2023", 
    "NVIDIA operating margin 2023"
  ],
  "sources": [
    {
      "company": "Microsoft",
      "year": "2023",
      "excerpt": "operating margin was 42% for fiscal year 2023, compared to 42% for fiscal year 2022...",
      "page": "25"
    }
  ]
}
```

## Configuration

Edit `config.py` to customize:

- **Companies**: Add/remove companies by updating `COMPANY_CIKS`
- **Years**: Modify `YEARS` list to include different fiscal years
- **Chunk Size**: Adjust `CHUNK_SIZE` for text processing
- **Search Results**: Change `TOP_K` for number of results returned

## Data Sources

The system uses official SEC 10-K filings from:
- **Google (Alphabet Inc.)** - CIK: 1652044
- **Microsoft Corporation** - CIK: 789019  
- **NVIDIA Corporation** - CIK: 1045810

Data is automatically downloaded from SEC EDGAR and processed into searchable chunks.

**Note**: The SEC EDGAR downloader may need updates due to changes in the SEC website structure. If automatic download fails, you can manually place 10-K HTML files in the respective company directories (`data/GOOGL/`, `data/MSFT/`, `data/NVDA/`).

## Architecture

- **`main.py`**: Entry point and system orchestration
- **`agent.py`**: Query decomposition and answer synthesis
- **`vector_store.py`**: Semantic search using FAISS
- **`text_processor.py`**: Document processing and chunking
- **`sec_downloader.py`**: SEC EDGAR data retrieval
- **`config.py`**: System configuration

## Requirements

- Python 3.8+
- Internet connection (for initial data download)
- ~500MB disk space (for processed data and index)

## Troubleshooting

**Data Download Issues**:
- Ensure internet connection is stable
- Check SEC EDGAR server status
- Run `python main.py --mode setup` to retry download
- If download fails, manually download 10-K HTML files and place them in `data/[COMPANY]/` directories

**SEC Downloader Issues**:
- The SEC EDGAR system may have changed structure
- If you get homepage HTML instead of filings, the downloader needs updating
- Manual download: Go to https://www.sec.gov/edgar/search/, search by CIK, download HTML files

**Memory Issues**:
- Reduce `CHUNK_SIZE` in `config.py`
- Lower `TOP_K` for fewer search results

**Search Quality**:
- Increase `CHUNK_SIZE` for better context
- Adjust `CHUNK_OVERLAP` for better continuity
