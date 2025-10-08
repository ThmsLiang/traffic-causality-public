#!/usr/bin/env python3
"""
app.py - Hugging Face Spaces wrapper for traffic causality reviewer
This wrapper launches the existing review.py UI with proper path configuration
"""

import sys
import os
from pathlib import Path

# Set up paths to find our modules
APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR))

# Import and run the review UI
# The review.py expects to be run from the project root, so we need to handle paths
import streamlit as st

# Configure Streamlit page
st.set_page_config(
    page_title="Traffic Causality Reviewer",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import and execute the review module
# This will execute all the Streamlit components in review.py
from ui import review

# Note: review.py contains all the Streamlit logic and will execute when imported
# No additional code needed here as the import executes the UI