import pytest
import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment automatically for all tests."""
    # Set test environment variables
    os.environ['TESTING'] = 'true'
    yield
    # Cleanup after tests
    if 'TESTING' in os.environ:
        del os.environ['TESTING']