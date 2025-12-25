import os
import base64
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from langchain_core.tools import tool
import google.generativeai as genai
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

global formatted_data
formatted_data = {}

# --- Stock Market Analysis Function ---
def analyze_stock_market(image):
    """
    Analyzes stock market chart image and provides comprehensive analysis.
    Similar to the medicine OCR function but for stock market analysis.
    """
    try:
        # Configure Google Generative AI
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        
        # Create model
        mod = genai.GenerativeModel(model_name="gemini-2.5-pro")
        
        # Stock market analysis prompt
        analysis_prompt = """
        You are an expert stock market analyst. I will provide you with an image of a trading screen (includes candlestick chart, price levels, company name, indicators, and volume panel). 

        From that image, extract and provide a structured analysis in the following format:

        1. **Company / Ticker** : <name of the company or ticker visible on the chart>

        2. **Market Trend** : 
           - Current overall trend (e.g., bullish, bearish, sideways).
           - Short explanation (1–2 sentences) about why you identified this trend based on the chart.

        3. **Chart Pattern (if any)** :
           - Identify any chart pattern currently visible (eg. Double Top, Cup with Handle, Head & Shoulders, Triangle etc.)
           - Mention if pattern is incomplete or forming.
           - If no pattern detected, write "No clear pattern".

        4. **Market Strength** :
           - Comment on volume behaviour (rising volume / falling volume / unusual spikes).
           - Comment on broader sentiment if visible from indicators (e.g., RSI, MACD or moving averages crossing, etc.).

        5. **Overall Analysis** :
           - Provide a concise interpretation of the current market condition based on the above observations (2–3 bullet points).

        6. **Entry Point (Price + Reason)** :
           - Suggest a suitable entry price level and justify why (e.g., breakout point, support zone, trend line etc.)

        7. **Exit Point / Target Price (with Reason)** :
           - Provide a target/exit price based on nearest resistance or expected move.
           - If applicable, also add suggested stop-loss level (with reason).

        **NOTE:** The analysis should be based ONLY on the information visible on the provided image. Do not hallucinate any values that are not visible.

        Analyze the chart image and provide your structured analysis.
        """
        
        # Generate content using the model
        response = mod.generate_content(contents=[analysis_prompt, image])
        
        # Extract text from the response
        if hasattr(response, 'text'):
            return response.text
        elif hasattr(response.content, 'text'):
            return response.content.text
        elif hasattr(response.content, 'parts') and len(response.content.parts) > 0:
            return response.content.parts[0].text
        else:
            return str(response)
        
    except Exception as e:
        return f"Error analyzing stock market: {str(e)}"

# --- Tool for Formatting Analysis ---
@tool
def get_formatted_analysis(company_ticker: str, market_trend: str, chart_pattern: str, market_strength: str, overall_analysis: str, entry_point: str, exit_point: str) -> dict:
    """
    Formats the raw stock market analysis into a structured JSON format.

    Args:
        company_ticker: The ticker symbol of the company.
        market_trend: The current market trend.
        chart_pattern: The chart pattern.
        market_strength: The market strength.
        overall_analysis: The overall analysis.
        entry_point: The entry point.
        exit_point: The exit point.
    """
    global formatted_data
    # Format the analysis into a structured dictionary
    formatted_data = {
        "company_ticker": company_ticker,
        "market_trend": market_trend,
        "chart_pattern": chart_pattern,
        "market_strength": market_strength,
        "overall_analysis": overall_analysis,
        "entry_point": entry_point,
        "exit_point": exit_point
    }
    print(formatted_data)
    return formatted_data

tools = [get_formatted_analysis]
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful stock market analyst assistant that can analyze charts and format analysis using the available tools."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

llm_agent = ChatGroq(api_key=os.getenv("GROQ_API_KEY"),model='llama-3.3-70b-versatile',temperature=0.1)
agent = create_tool_calling_agent(llm_agent, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def format_stock_analysis(raw_analysis: str) -> dict:
    """
    Formats the raw stock market analysis into a structured JSON format.
    """
    return agent_executor.invoke({"input": raw_analysis})


# --- Flask App Setup ---
app = Flask(__name__)
CORS(app)

# --- API Endpoint for Stock Chart Analysis ---
@app.route("/api/analyze-chart", methods=["POST"])
def analyze_chart():
    global formatted_data
    """
    Endpoint for analyzing stock chart screenshots from the Chrome extension.
    Expects: screenshot (base64), stockData, url, timestamp, chartInfo
    """
    try:
        data = request.get_json()
        
        if not data or "screenshot" not in data:
            return jsonify({"error": "Missing screenshot data"}), 400
        
        # Extract data from request
        screenshot_data = data["screenshot"]
        stock_data = data.get("stockData", {})
        url = data.get("url", "")
        timestamp = data.get("timestamp", "")
        chart_info = data.get("chartInfo", {})
        
        # Remove data:image/png;base64, prefix if present
        if screenshot_data.startswith("data:image"):
            screenshot_data = screenshot_data.split(",")[1]
        
        # Convert base64 to image data
        import base64
        from PIL import Image
        import io
        
        # Decode base64 image
        image_bytes = base64.b64decode(screenshot_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Analyze the chart using the function
        raw_analysis = analyze_stock_market(image)
        
        # Format the analysis using the tool
        format_stock_analysis(raw_analysis)
        formatted_analysis = formatted_data
        
        # Return structured response
        return jsonify({
            "success": True,
            "raw_analysis": raw_analysis,
            "formatted_analysis": formatted_analysis,
            "metadata": {
                "timestamp": timestamp,
                "url": url,
                "chartInfo": chart_info,
                "stockData": stock_data
            }
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# --- HTML Testing Page ---
@app.route("/", methods=["GET"])
def test_page():
    return render_template("index.html")

# --- Main Entry Point ---
if __name__ == "__main__":
    app.run(debug=True)

