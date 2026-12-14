from src.api.main import app as original_app
from monitoring import Monitor
app = Monitor(original_app)
