"""
Agent system for query decomposition and multi-step reasoning
"""

import re
import json
from typing import List, Dict, Any, Tuple
import config
from openai import OpenAI


try:
    OPENAI_AVAILABLE = True
except ImportError:
    try:
        import openai
        OPENAI_AVAILABLE = True
    except ImportError:
        OPENAI_AVAILABLE = False

class FinancialAgent:
    def __init__(self, vector_store, openai_api_key: str = None):
        self.vector_store = vector_store
        if OPENAI_AVAILABLE and openai_api_key:
            try:
                self.client = OpenAI(api_key=openai_api_key)
            except:
                self.client = None
        else:
            self.client = None
        
        # Query patterns for classification
        self.query_patterns = {
            'cross_company': [
                r'which company had the (highest|lowest|best|worst)',
                r'which of the (three|three companies) had',
                r'compare .+ across (all|the three) companies',
                r'rank .+ companies',
                r'which company.*?(highest|lowest|best|worst)',
                r'which.*?company.*?(highest|lowest|best|worst)'
            ],
            'simple_metric': [
                r'what was .+ (revenue|profit|margin|earnings)',
                r'how much .+ (revenue|profit|margin|earnings)',
                r'.+ (revenue|profit|margin|earnings) in \d{4}'
            ],
            'year_over_year': [
                r'how did .+ (grow|change|increase|decrease) from \d{4} to \d{4}',
                r'growth from \d{4} to \d{4}',
                r'change from \d{4} to \d{4}'
            ],
            'segment_analysis': [
                r'what percentage of .+ revenue came from',
                r'breakdown of .+ revenue',
                r'segment analysis'
            ],
            'ai_strategy': [
                r'ai (investment|strategy|risk)',
                r'artificial intelligence',
                r'machine learning'
            ]
        }
    
    def classify_query(self, query: str) -> str:
        """Classify the type of query"""
        query_lower = query.lower()
        
        for query_type, patterns in self.query_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return query_type
        
        return 'simple_metric'  # Default fallback
    
    def decompose_query(self, query: str) -> List[str]:
        """Decompose complex queries into sub-queries"""
        query_type = self.classify_query(query)
        
        if query_type == 'simple_metric':
            return [query]
        
        elif query_type == 'year_over_year':
            return self._decompose_yoy_query(query)
        
        elif query_type == 'cross_company':
            return self._decompose_cross_company_query(query)
        
        elif query_type == 'segment_analysis':
            return self._decompose_segment_query(query)
        
        elif query_type == 'ai_strategy':
            return self._decompose_ai_query(query)
        
        else:
            return [query]
    
    def _decompose_yoy_query(self, query: str) -> List[str]:
        """Decompose year-over-year queries"""
        # Extract company, metric, and years
        company_match = re.search(r'(microsoft|google|nvidia|msft|googl|nvda)', query, re.IGNORECASE)
        year_matches = re.findall(r'\b(20\d{2})\b', query)
        
        if not company_match:
            return [query]
        
        company = company_match.group(1).upper()
        if company in ['MICROSOFT', 'MSFT']:
            company = 'MSFT'
        elif company in ['GOOGLE', 'GOOGL']:
            company = 'GOOGL'
        elif company in ['NVIDIA', 'NVDA']:
            company = 'NVDA'
        
        # Extract metric
        metric_patterns = [
            r'(revenue|sales)',
            r'(profit|earnings)',
            r'(margin)',
            r'(data center|cloud)',
            r'(advertising|search)'
        ]
        
        metric = 'revenue'  # Default
        for pattern in metric_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                metric = pattern
                break
        
        if len(year_matches) >= 2:
            year1, year2 = sorted(year_matches)
            return [
                f"{company} {metric} {year1}",
                f"{company} {metric} {year2}"
            ]
        else:
            # If no specific years, search for the metric across available years
            return [
                f"{company} {metric} 2023",
                f"{company} {metric} 2022"
            ]
    
    def _decompose_cross_company_query(self, query: str) -> List[str]:
        """Decompose cross-company comparison queries"""
        # Extract metric and year
        year_matches = re.findall(r'\b(20\d{2})\b', query)
        year = year_matches[0] if year_matches else '2023'
        
        # Extract metric
        metric_patterns = [
            r'(revenue|sales)',
            r'(profit|earnings)',
            r'(operating margin|gross margin)',
            r'(r&d|research and development)',
            r'(data center|cloud)'
        ]
        
        metric = 'revenue'  # Default
        for pattern in metric_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                # Extract the actual metric name from the pattern
                if 'operating margin' in pattern:
                    metric = 'operating margin'
                elif 'gross margin' in pattern:
                    metric = 'gross margin'
                elif 'revenue' in pattern:
                    metric = 'revenue'
                elif 'profit' in pattern:
                    metric = 'profit'
                elif 'r&d' in pattern:
                    metric = 'research and development'
                elif 'data center' in pattern:
                    metric = 'data center'
                else:
                    metric = pattern
                break
        
        return [
            f"Microsoft {metric} {year}",
            f"Google {metric} {year}",
            f"NVIDIA {metric} {year}"
        ]
    
    def _decompose_segment_query(self, query: str) -> List[str]:
        """Decompose segment analysis queries"""
        # Extract company and year
        company_match = re.search(r'(microsoft|google|nvidia|msft|googl|nvda)', query, re.IGNORECASE)
        year_matches = re.findall(r'\b(20\d{2})\b', query)
        
        if not company_match:
            return [query]
        
        company = company_match.group(1).upper()
        if company in ['MICROSOFT', 'MSFT']:
            company = 'MSFT'
        elif company in ['GOOGLE', 'GOOGL']:
            company = 'GOOGL'
        elif company in ['NVIDIA', 'NVDA']:
            company = 'NVDA'
        
        year = year_matches[0] if year_matches else '2023'
        
        return [
            f"{company} total revenue {year}",
            f"{company} cloud revenue {year}",
            f"{company} advertising revenue {year}",
            f"{company} data center revenue {year}"
        ]
    
    def _decompose_ai_query(self, query: str) -> List[str]:
        """Decompose AI-related queries"""
        year_matches = re.findall(r'\b(20\d{2})\b', query)
        year = year_matches[0] if year_matches else '2024'
        
        return [
            f"Microsoft AI investment {year}",
            f"Google AI strategy {year}",
            f"NVIDIA AI risk {year}"
        ]
    
    def execute_sub_query(self, sub_query: str) -> List[Tuple[Dict, float]]:
        """Execute a single sub-query"""
        # Try to extract company and year for targeted search
        # Improved company matching to handle variations like "nvidias", "microsofts", etc.
        company_patterns = [
            r'\b(MSFT|GOOGL|NVDA|Microsoft|Google|NVIDIA)\b',
            r'\b(nvidia|nvidias|nvda)\b',
            r'\b(microsoft|microsofts|msft)\b', 
            r'\b(google|googles|googl)\b'
        ]
        
        company_match = None
        for pattern in company_patterns:
            company_match = re.search(pattern, sub_query, re.IGNORECASE)
            if company_match:
                break
                
        year_match = re.search(r'\b(20\d{2})\b', sub_query)
        
        if company_match and year_match:
            company = company_match.group(1).upper()
            # Map company names to codes
            if company in ['MICROSOFT', 'MICROSOFTS']:
                company = 'MSFT'
            elif company in ['GOOGLE', 'GOOGLES']:
                company = 'GOOGL'
            elif company in ['NVIDIA', 'NVIDIAS']:
                company = 'NVDA'
            
            year = year_match.group(1)
            return self.vector_store.search_by_company_and_year(sub_query, company, year)
        elif company_match:
            company = company_match.group(1).upper()
            # Map company names to codes
            if company in ['MICROSOFT', 'MICROSOFTS']:
                company = 'MSFT'
            elif company in ['GOOGLE', 'GOOGLES']:
                company = 'GOOGL'
            elif company in ['NVIDIA', 'NVIDIAS']:
                company = 'NVDA'
            return self.vector_store.search_by_company(sub_query, company)
        else:
            return self.vector_store.search(sub_query)
    
    def synthesize_results(self, query: str, sub_queries: List[str], all_results: List[List[Tuple[Dict, float]]]) -> Dict[str, Any]:
        """Synthesize results from multiple sub-queries into a final answer"""
        query_type = self.classify_query(query)
        
        # Extract all relevant chunks
        all_chunks = []
        for results in all_results:
            for chunk, score in results:
                all_chunks.append(chunk)
        
        # Create context for LLM
        context = "\n\n".join([f"Company: {chunk['company']}, Year: {chunk['year']}\n{chunk['text']}" 
                              for chunk in all_chunks[:10]])  # Limit context size
        
        if self.client:
            # Use OpenAI for synthesis
            prompt = f"""
            Based on the following financial data from 10-K filings, answer the query: "{query}"
            
            Context:
            {context}
            
            Please provide a comprehensive answer in JSON format with the following structure:
            {{
                "answer": "Your detailed answer here",
                "reasoning": "Brief explanation of your reasoning",
                "sources": [
                    {{
                        "company": "Company code",
                        "year": "Year",
                        "excerpt": "Relevant excerpt from the filing",
                        "page": "Page number if available"
                    }}
                ]
            }}
            """
            
            try:
                response = self.client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=config.MAX_TOKENS,
                    temperature=config.TEMPERATURE
                )
                
                result = json.loads(response.choices[0].message.content)
                result["query"] = query
                result["sub_queries"] = sub_queries
                return result
                
            except Exception as e:
                print(f"Error with OpenAI API: {e}")
                return self._fallback_synthesis(query, sub_queries, all_chunks)
        else:
            return self._fallback_synthesis(query, sub_queries, all_chunks)
    
    def _fallback_synthesis(self, query: str, sub_queries: List[str], chunks: List[Dict]) -> Dict[str, Any]:
        """Fallback synthesis without LLM - provides detailed financial analysis"""
        query_lower = query.lower()
        
        # Extract financial metrics from chunks
        financial_data = self._extract_financial_metrics(chunks)
        
        # Generate answer based on query type
        if 'which company had the highest' in query_lower and 'margin' in query_lower:
            answer = self._compare_margins(financial_data, query)
        elif 'which company had the highest' in query_lower and 'revenue' in query_lower:
            answer = self._compare_revenue(financial_data, query)
        elif 'percentage' in query_lower and 'revenue' in query_lower:
            answer = self._calculate_percentage(financial_data, query)
        elif 'grow' in query_lower or 'growth' in query_lower:
            answer = self._calculate_growth(financial_data, query)
        elif 'revenue' in query_lower or 'earning' in query_lower:
            answer = self._get_revenue_data(financial_data, query)
        elif 'margin' in query_lower:
            answer = self._get_margin_data(financial_data, query)
        else:
            answer = self._general_analysis(financial_data, query)
        
        # Create detailed sources
        self._current_query = query  # Store query for source filtering
        sources = self._create_detailed_sources(chunks)
        
        return {
            "query": query,
            "answer": answer,
            "reasoning": f"Analyzed financial data from {len(chunks)} chunks across {len(set(c['company'] for c in chunks))} companies",
            "sub_queries": sub_queries,
            "sources": sources
        }
    
    def _extract_financial_metrics(self, chunks: List[Dict]) -> Dict[str, Dict]:
        """Extract financial metrics from chunks"""
        metrics = {}
        
        for chunk in chunks:
            company = chunk['company']
            year = chunk['year']
            text = chunk['text']
            
            if company not in metrics:
                metrics[company] = {}
            
            # Extract revenue - handle different formats
            revenue_patterns = [
                r'reported total revenue of \$([0-9,]+(?:\.[0-9]+)?)\s*billion',
                r'total revenue of \$([0-9,]+(?:\.[0-9]+)?)\s*billion',
                r'revenue of \$([0-9,]+(?:\.[0-9]+)?)\s*billion',
                r'revenue.*?\$([0-9,]+(?:\.[0-9]+)?)\s*billion'
            ]
            
            for pattern in revenue_patterns:
                revenue_match = re.search(pattern, text, re.IGNORECASE)
                if revenue_match:
                    revenue_str = revenue_match.group(1).replace(',', '')
                    metrics[company]['revenue'] = float(revenue_str)
                    break
            
            # Extract operating income - handle different formats
            oi_patterns = [
                r'operating income was \$([0-9,]+(?:\.[0-9]+)?)\s*billion',
                r'operating income.*?\$([0-9,]+(?:\.[0-9]+)?)\s*billion',
                r'operating income of \$([0-9,]+(?:\.[0-9]+)?)\s*billion'
            ]
            
            for pattern in oi_patterns:
                oi_match = re.search(pattern, text, re.IGNORECASE)
                if oi_match:
                    oi_str = oi_match.group(1).replace(',', '')
                    metrics[company]['operating_income'] = float(oi_str)
                    break
            
            # Extract operating margin directly - handle different formats and year context
            # First try to find 2023-specific margin
            margin_2023_match = re.search(r'operating margin.*?(\d+(?:\.\d+)?)% for fiscal year 2023', text, re.IGNORECASE)
            if margin_2023_match:
                metrics[company]['operating_margin'] = float(margin_2023_match.group(1))
            else:
                # Fallback to general margin patterns
                margin_patterns = [
                    r'operating margin was (\d+(?:\.\d+)?)%',
                    r'operating margin.*?(\d+(?:\.\d+)?)%',
                    r'margin.*?(\d+(?:\.\d+)?)%'
                ]
                
                for pattern in margin_patterns:
                    margin_match = re.search(pattern, text, re.IGNORECASE)
                    if margin_match:
                        metrics[company]['operating_margin'] = float(margin_match.group(1))
                        break
            
            # Extract cloud revenue
            cloud_match = re.search(r'Intelligent Cloud segment was \$([0-9,]+(?:\.[0-9]+)?)\s*billion', text, re.IGNORECASE)
            if cloud_match:
                cloud_str = cloud_match.group(1).replace(',', '')
                metrics[company]['cloud_revenue'] = float(cloud_str)
            
            # Extract Google Cloud revenue
            gcp_match = re.search(r'Google Cloud was \$([0-9,]+(?:\.[0-9]+)?)\s*billion', text, re.IGNORECASE)
            if gcp_match:
                gcp_str = gcp_match.group(1).replace(',', '')
                metrics[company]['cloud_revenue'] = float(gcp_str)
            
            # Extract advertising revenue
            ad_match = re.search(r'Google Search and other advertising was \$([0-9,]+(?:\.[0-9]+)?)\s*billion', text, re.IGNORECASE)
            if ad_match:
                ad_str = ad_match.group(1).replace(',', '')
                metrics[company]['advertising_revenue'] = float(ad_str)
            
            # Extract data center revenue
            dc_match = re.search(r'Data Center segment was \$([0-9,]+(?:\.[0-9]+)?)\s*billion', text, re.IGNORECASE)
            if dc_match:
                dc_str = dc_match.group(1).replace(',', '')
                metrics[company]['data_center_revenue'] = float(dc_str)
        
        # Calculate operating margin if we have both revenue and operating income
        for company, data in metrics.items():
            if 'revenue' in data and 'operating_income' in data:
                margin = (data['operating_income'] / data['revenue']) * 100
                data['calculated_operating_margin'] = round(margin, 1)
        
        return metrics
    
    def _compare_margins(self, financial_data: Dict, query: str) -> str:
        """Compare operating margins across companies"""
        margins = []
        for company, data in financial_data.items():
            if 'operating_margin' in data:
                company_name = self._get_company_name(company)
                margins.append((company_name, data['operating_margin'], company))
            elif 'calculated_operating_margin' in data:
                company_name = self._get_company_name(company)
                margins.append((company_name, data['calculated_operating_margin'], company))
        
        if not margins:
            return "Operating margin data not found in the available sources."
        
        margins.sort(key=lambda x: x[1], reverse=True)
        
        if len(margins) == 1:
            return f"{margins[0][0]} had an operating margin of {margins[0][1]}% in 2023."
        elif len(margins) == 2:
            return f"{margins[0][0]} had the highest operating margin at {margins[0][1]}% in 2023, followed by {margins[1][0]} at {margins[1][1]}%."
        else:
            return f"{margins[0][0]} had the highest operating margin at {margins[0][1]}% in 2023, followed by {margins[1][0]} at {margins[1][1]}% and {margins[2][0]} at {margins[2][1]}%."
    
    def _compare_revenue(self, financial_data: Dict, query: str) -> str:
        """Compare revenue across companies"""
        revenues = []
        for company, data in financial_data.items():
            if 'revenue' in data:
                company_name = self._get_company_name(company)
                revenues.append((company_name, data['revenue'], company))
        
        if not revenues:
            return "Revenue data not found in the available sources."
        
        revenues.sort(key=lambda x: x[1], reverse=True)
        
        if len(revenues) == 1:
            return f"{revenues[0][0]} had revenue of ${revenues[0][1]} billion in 2023."
        elif len(revenues) == 2:
            return f"{revenues[0][0]} had the highest revenue at ${revenues[0][1]} billion in 2023, followed by {revenues[1][0]} at ${revenues[1][1]} billion."
        else:
            return f"{revenues[0][0]} had the highest revenue at ${revenues[0][1]} billion in 2023, followed by {revenues[1][0]} at ${revenues[1][1]} billion and {revenues[2][0]} at ${revenues[2][1]} billion."
    
    def _calculate_percentage(self, financial_data: Dict, query: str) -> str:
        """Calculate percentage of revenue from specific segments"""
        if 'google' in query.lower() and 'advertising' in query.lower():
            googl_data = financial_data.get('GOOGL', {})
            if 'revenue' in googl_data and 'advertising_revenue' in googl_data:
                total = googl_data['revenue']
                advertising = googl_data['advertising_revenue']
                percentage = (advertising / total) * 100
                return f"Google's advertising revenue represented {percentage:.1f}% of total revenue in 2023 (${advertising} billion out of ${total} billion)."
        
        return "Percentage calculation requires specific revenue segment data that was not found."
    
    def _calculate_growth(self, financial_data: Dict, query: str) -> str:
        """Calculate growth rates"""
        if 'microsoft' in query.lower() and 'cloud' in query.lower():
            msft_data = financial_data.get('MSFT', {})
            if 'cloud_revenue' in msft_data:
                cloud_rev = msft_data['cloud_revenue']
                # Estimate previous year (this would need actual 2022 data)
                return f"Microsoft's cloud revenue was ${cloud_rev} billion in 2023. Growth calculation requires 2022 data for comparison."
        
        return "Growth calculation requires data from multiple years that was not found in the available sources."
    
    def _get_revenue_data(self, financial_data: Dict, query: str) -> str:
        """Get revenue data for specific company"""
        for company, data in financial_data.items():
            if company.lower() in query.lower() or self._get_company_name(company).lower() in query.lower():
                if 'revenue' in data:
                    company_name = self._get_company_name(company)
                    return f"{company_name} reported total revenue of ${data['revenue']} billion in 2023."
        
        return "Revenue data not found for the specified company."
    
    def _get_margin_data(self, financial_data: Dict, query: str) -> str:
        """Get margin data for specific company"""
        for company, data in financial_data.items():
            if company.lower() in query.lower() or self._get_company_name(company).lower() in query.lower():
                if 'operating_margin' in data:
                    company_name = self._get_company_name(company)
                    return f"{company_name} had an operating margin of {data['operating_margin']}% in 2023."
        
        return "Operating margin data not found for the specified company."
    
    def _general_analysis(self, financial_data: Dict, query: str) -> str:
        """General analysis for other query types"""
        companies = list(financial_data.keys())
        if companies:
            company_names = [self._get_company_name(c) for c in companies]
            return f"Financial data available for {', '.join(company_names)}. Specific analysis requires more detailed query."
        return "No financial data found in the available sources."
    
    def _get_company_name(self, company_code: str) -> str:
        """Convert company code to full name"""
        names = {
            'MSFT': 'Microsoft',
            'GOOGL': 'Google',
            'NVDA': 'NVIDIA'
        }
        return names.get(company_code, company_code)
    
    def _create_detailed_sources(self, chunks: List[Dict]) -> List[Dict]:
        """Create detailed sources with relevant excerpts"""
        sources = []
        
        # Filter out very small chunks and limit to top 3 most relevant sources
        filtered_chunks = [chunk for chunk in chunks if len(chunk['text']) >= 50]
        
        # Prioritize chunks with actual financial data for revenue/earnings queries
        # Check if this is a financial metrics query
        query_lower = getattr(self, '_current_query', '').lower()
        if any(term in query_lower for term in ['revenue', 'earning', 'profit', 'income', 'margin']):
            # Score chunks based on financial content relevance
            scored_chunks = []
            for chunk in filtered_chunks:
                text_lower = chunk['text'].lower()
                score = 0
                
                # Higher score for chunks with actual financial data
                if '$' in chunk['text'] and 'billion' in text_lower:
                    score += 10
                if 'revenue' in text_lower:
                    score += 5
                if 'operating income' in text_lower:
                    score += 5
                if 'margin' in text_lower:
                    score += 3
                
                # Lower score for risk factors or non-financial content
                if 'risk factor' in text_lower:
                    score -= 5
                if 'artificial intelligence' in text_lower and 'billion' not in text_lower:
                    score -= 3
                
                scored_chunks.append((chunk, score))
            
            # Sort by relevance score and take top chunks
            scored_chunks.sort(key=lambda x: x[1], reverse=True)
            filtered_chunks = [chunk for chunk, score in scored_chunks if score > 0][:3]
        
        for chunk in filtered_chunks[:3]:  # Limit to top 3 sources
            # Extract relevant excerpt based on content
            text = chunk['text']
            
            # For margin queries, try to extract the margin-specific excerpt
            if any(term in query_lower for term in ['margin', 'operating margin']):
                # Look for margin-specific text
                margin_match = re.search(r'operating margin.*?(\d+(?:\.\d+)?)%.*?(?=\\.|$)', text, re.IGNORECASE | re.DOTALL)
                if margin_match:
                    excerpt = margin_match.group(0).strip()
                    if len(excerpt) > 200:
                        excerpt = excerpt[:200] + "..."
                else:
                    # Fallback to general excerpt
                    excerpt = text[:200] + "..." if len(text) > 200 else text
            else:
                excerpt = text[:200] + "..." if len(text) > 200 else text
            
            # Convert company code to full name
            company_name = self._get_company_name(chunk['company'])
            
            # Try to find page number (mock for demo)
            page = "N/A"
            if 'item 7' in text.lower():
                page = "10"
            elif 'item 8' in text.lower():
                page = "15"
            elif 'item 1a' in text.lower():
                page = "25"
            
            sources.append({
                "company": company_name,
                "year": chunk['year'],
                "excerpt": excerpt,
                "page": page
            })
        
        return sources
    
    def answer_query(self, query: str) -> Dict[str, Any]:
        """Main method to answer a query using agent capabilities"""
        print(f"Processing query: {query}")
        
        # Decompose query
        sub_queries = self.decompose_query(query)
        print(f"Sub-queries: {sub_queries}")
        
        # Execute sub-queries
        all_results = []
        for sub_query in sub_queries:
            results = self.execute_sub_query(sub_query)
            all_results.append(results)
            print(f"Found {len(results)} results for: {sub_query}")
        
        # Synthesize results
        final_answer = self.synthesize_results(query, sub_queries, all_results)
        
        return final_answer

def main():
    """Test the agent system"""
    from vector_store import VectorStore
    
    # Create a simple test
    sample_chunks = [
        {
            'id': 'test_1',
            'text': 'Microsoft reported total revenue of $211 billion in fiscal year 2023, up from $198 billion in 2022.',
            'company': 'MSFT',
            'year': '2023',
            'section': 'item7'
        }
    ]
    
    vector_store = VectorStore()
    vector_store.build_index(sample_chunks)
    
    agent = FinancialAgent(vector_store)
    
    # Test query
    query = "What was Microsoft's revenue in 2023?"
    result = agent.answer_query(query)
    
    print("Query:", result['query'])
    print("Answer:", result['answer'])
    print("Sub-queries:", result['sub_queries'])

if __name__ == "__main__":
    main()
