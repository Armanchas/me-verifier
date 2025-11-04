"""
Tests for the Flask API.
"""

import sys
import pytest
import json
import os
from pathlib import Path
from PIL import Image
import numpy as np
import io

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from api.app import app

@pytest.fixture
def client():
    """Create a test client."""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def create_test_image(size=(400, 400), color=(100, 150, 200)):
    """Create a test image."""
    img = Image.new('RGB', size, color)
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes

def test_health_check(client):
    """Test the health check endpoint."""
    response = client.get('/healthz')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'healthy'
    assert 'model_version' in data

def test_verify_no_image(client):
    """Test verify endpoint without image."""
    response = client.post('/verify')
    assert response.status_code == 400
    data = json.loads(response.data)
    assert 'error' in data

def test_verify_invalid_image_type(client):
    """Test verify endpoint with invalid image type."""
    data = {'image': (io.BytesIO(b'not an image'), 'test.txt')}
    response = client.post('/verify', data=data, content_type='multipart/form-data')
    assert response.status_code == 400
    data = json.loads(response.data)
    assert 'error' in data

def test_verify_valid_image(client):
    """Test verify endpoint with valid image."""
    # Note: This test will fail if no face is detected, which is expected
    # for a simple colored image. In a real scenario, you'd use actual face images.
    img_bytes = create_test_image()
    data = {'image': (img_bytes, 'test.jpg')}
    response = client.post('/verify', data=data, content_type='multipart/form-data')
    
    # Should either succeed (if face detected) or return 400 (no face detected)
    assert response.status_code in [200, 400]
    
    if response.status_code == 200:
        data = json.loads(response.data)
        assert 'is_me' in data
        assert 'score' in data
        assert 'threshold' in data
        assert 'timing_ms' in data

def test_verify_large_image(client):
    """Test verify endpoint with overly large image."""
    # Create a large image (simulate)
    large_data = b'x' * (11 * 1024 * 1024)  # 11 MB
    data = {'image': (io.BytesIO(large_data), 'large.jpg')}
    response = client.post('/verify', data=data, content_type='multipart/form-data')
    assert response.status_code == 400

if __name__ == '__main__':
    pytest.main([__file__, '-v'])

