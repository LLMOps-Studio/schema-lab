import time
import random
from prometheus_client import start_http_server, Gauge, Counter
from schema_lab.monitoring.batch_processor import SchemaBatchProcessor

# Define Prometheus Metrics for Observability
EXTRACTION_SUCCESS_RATE = Gauge(
    'cv_extraction_success_rate', 
    'Current rolling success rate of CV JSON extraction'
)
SCHEMA_ERROR_COUNTER = Counter(
    'cv_schema_error_count', 
    'Total schema validation errors categorized by drift type', 
    ['error_type']
)
PROCESSED_CV_COUNTER = Counter(
    'cv_processed_total', 
    'Total number of CVs processed by the extraction pipeline'
)

def run_metrics_server(port: int = 8080):
    """
    Starts a Prometheus metrics server and continuously processes 
    synthetic CVs to simulate real-time production traffic and schema drift.
    """
    print(f"🚀 Starting Prometheus Metrics Server on http://localhost:{port}/metrics")
    start_http_server(port)
    
    processor = SchemaBatchProcessor()
    
    try:
        dataset = processor.load_data()
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        return

    total_processed = 0
    total_success = 0

    print("🔄 Simulating real-time CV extraction traffic. Press Ctrl+C to stop.")
    
    while True:
        # Pick a random CV to simulate incoming streaming traffic
        cv_item = random.choice(dataset)
        
        total_processed += 1
        PROCESSED_CV_COUNTER.inc()
        
        try:
            # Attempt LLM extraction and strict Pydantic validation
            processor.agent.extract(cv_item["text"])
            total_success += 1
            
        except Exception as e:
            # Classify and log the schema drift error to Prometheus
            error_type = processor._classify_error(str(e))
            SCHEMA_ERROR_COUNTER.labels(error_type=error_type).inc()
        
        # Update the success rate gauge
        current_rate = total_success / total_processed
        EXTRACTION_SUCCESS_RATE.set(current_rate)
        
        # Print to console for visual feedback during the simulation
        print(f"[Live Traffic] Processed {cv_item['id']} | Current Success Rate: {current_rate*100:.1f}%")
        
        # Sleep for 3 seconds to simulate interval between incoming requests
        time.sleep(3)

if __name__ == "__main__":
    run_metrics_server()