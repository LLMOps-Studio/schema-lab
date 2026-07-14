import pytest
from pydantic import ValidationError
from schema_lab.schemas.cv_schema import CVSchema

def test_valid_cv_schema():
    """Test that valid extraction data successfully creates a CVSchema object."""
    valid_data = {
        "full_name": "Jane Doe",
        "years_of_experience": 8,
        "skills": ["Python", "Kubernetes", "AWS"],
        "education": "MSc Computer Science"
    }
    
    cv = CVSchema(**valid_data)
    
    assert cv.full_name == "Jane Doe"
    assert cv.years_of_experience == 8
    assert len(cv.skills) == 3

def test_missing_field_cv_schema():
    """Test that missing required fields trigger a ValidationError."""
    missing_data = {
        "full_name": "Jane Doe",
        # 'years_of_experience' and 'education' are missing
        "skills": ["Python"]
    }
    
    with pytest.raises(ValidationError) as exc_info:
        CVSchema(**missing_data)
        
    assert "Field required" in str(exc_info.value)

def test_wrong_type_cv_schema():
    """Test that incorrect data types (e.g., string instead of int) trigger a ValidationError."""
    wrong_type_data = {
        "full_name": "Jane Doe",
        "years_of_experience": "eight years",  # Should be an int
        "skills": ["Python"],
        "education": "MSc"
    }
    
    with pytest.raises(ValidationError) as exc_info:
        CVSchema(**wrong_type_data)
        
    assert "Input should be a valid integer" in str(exc_info.value)