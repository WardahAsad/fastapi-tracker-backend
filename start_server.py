#!/usr/bin/env python3
"""
Startup script for the Menstrual Cycle Prediction API
"""

import uvicorn
import os
import sys
from pathlib import Path

def check_required_files():
    """Check if all required model files are present"""
    required_files = [
        "lightgbm_model.pkl",
        "xgboost_model.pkl", 
        "enhanced_hybrid_modelVer3.pth",
        "scaler_X.pkl",
        "scaler_Y.pkl",
        "m (1).csv",
        "X_sequences.npy",
        "Y_sequences.npy"
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"   - {file}")
        print("\nPlease ensure all model files are in the current directory.")
        return False
    
    print("✅ All required files found!")
    return True

def main():
    """Start the FastAPI server"""
    print("🚀 Starting Menstrual Cycle Prediction API...")
    print("=" * 50)
    
    # Check for required files
    if not check_required_files():
        sys.exit(1)
    
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    reload = os.getenv("RELOAD", "false").lower() == "true"
    
    print(f"📡 Server will run on: http://{host}:{port}")
    print(f"🔄 Auto-reload: {reload}")
    print("=" * 50)
    
    try:
        # Start the server
        uvicorn.run(
            "main:app",
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 