import json
import random
from pathlib import Path


def generate_synthetic_cvs(output_path: Path, count: int = 50):
    """
    Generates synthetic CV texts with various edge cases to test LLM extraction reliability.
    Edge cases include: missing fields, excessive noise, non-standard formatting.
    """
    first_names = ["John", "Jane", "Alex", "Maria", "David", "Sarah", "Michael", "Emma"]
    last_names = [
        "Doe",
        "Smith",
        "Johnson",
        "Garcia",
        "Brown",
        "Miller",
        "Davis",
        "Wilson",
    ]
    skills_pool = [
        "Python",
        "Java",
        "SQL",
        "Machine Learning",
        "Docker",
        "Kubernetes",
        "AWS",
        "React",
        "C++",
        "Agile",
    ]
    education_pool = [
        "BSc Computer Science",
        "MSc Data Science",
        "High School Diploma",
        "PhD in Physics",
        "B.A. Business",
    ]

    cvs = []

    for i in range(count):
        # Base attributes
        name = f"{random.choice(first_names)} {random.choice(last_names)}"
        years_exp = random.randint(0, 15)
        skills = random.sample(skills_pool, k=random.randint(1, 5))
        education = random.choice(education_pool)

        # Scenario selection for Drift/Robustness testing
        scenario = random.choices(
            ["standard", "missing_education", "missing_experience", "noisy_text"],
            weights=[0.4, 0.2, 0.2, 0.2],
            k=1,
        )[0]

        if scenario == "standard":
            text = f"Resume\nName: {name}\nExperience: {years_exp} years working in tech.\nSkills: {', '.join(skills)}\nEducation: {education}."
            expected_status = "PASS"

        elif scenario == "missing_education":
            text = f"Hi, I am {name}. I have been working for {years_exp} years. I know how to use {', '.join(skills)}. Hire me!"
            expected_status = "MISSING_FIELD"

        elif scenario == "missing_experience":
            text = f"Candidate Profile\nName: {name}\nDegree: {education}\nTechnical Proficiencies: {', '.join(skills)}."
            expected_status = "MISSING_FIELD"

        elif scenario == "noisy_text":
            text = (
                f"My name is {name}. I love playing guitar and walking my dog on weekends. "
                f"By the way, I studied {education}. My favorite color is blue. "
                f"Professionally, I have {years_exp} yrs of exp. I'm good at {', '.join(skills)}."
            )
            expected_status = "PASS"  # Noisy but contains all data

        cvs.append(
            {
                "id": f"cv_{i:03d}",
                "scenario": scenario,
                "text": text,
                "expected_status": expected_status,
            }
        )

    # Save to disk
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cvs, f, indent=4)

    print(f"✅ Generated {count} synthetic CVs at {output_path}")


if __name__ == "__main__":
    # Ensure it points to data/synthetic/synthetic_cvs.json relative to project root
    output_file = (
        Path(__file__).parent.parent.parent.parent
        / "data"
        / "synthetic"
        / "synthetic_cvs.json"
    )
    generate_synthetic_cvs(output_file, count=50)
