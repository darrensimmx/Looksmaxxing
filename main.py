"""
Proof-of-concept: Face Attractiveness Evaluator
"""

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

HF_MODEL_NAME = "dima806/attractive_faces_celebs_detection"
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in environment variables. Please check your .env file.")
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

VISION_PROMPT_TEMPLATE = """
You are a face aesthetics analyst. Analyze the given face image with the following score from our machine-learning model: {score}/5

Provide ONE clear analysis for each feature, following this EXACT format for each section, with NO repetitions:

1. Skin Condition/Tone:
   • Good: [what's positive]
   • Bad: [what could be better]
   • Improvement: [specific suggestions]

2. Eyebrow Shape:
   • Good: [what's positive]
   • Bad: [what could be better]
   • Improvement: [specific suggestions]

3. Cheekbone Structure:
   • Good: [what's positive]
   • Bad: [what could be better]
   • Improvement: [specific suggestions]

4. Jawline:
   • Good: [what's positive]
   • Bad: [what could be better]
   • Improvement: [specific suggestions]

Finally, provide a brief summary explaining why the score is {score}/5.
Ensure your response is concise, without any repetition of sections.
"""

def predict_score(image_path):
    processor = AutoImageProcessor.from_pretrained(HF_MODEL_NAME)
    model = AutoModelForImageClassification.from_pretrained(HF_MODEL_NAME)

    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    pred_class = int(torch.argmax(logits, dim=1))
    # Convert to probability using softmax
    probabilities = torch.nn.functional.softmax(logits, dim=1)
    score = float(probabilities[0][pred_class])  # Get the confidence score (0-1)
    # Convert from 0-1 scale to 1-5 scale
    scaled_score = 1 + (score * 4)  # This ensures the score is between 1 and 5
    return round(scaled_score)

def get_gemini_explanation(image_path, score):
    print("Using Gemini API key ending with:", os.environ["GOOGLE_API_KEY"][-4:])
    prompt = VISION_PROMPT_TEMPLATE.format(score=score)
    img = Image.open(image_path).convert("RGB")
    
    # Debug prints
    print("\nDebug Info:")
    print("1. Image loaded:", img.size, img.mode)
    print("2. Prompt being sent:")
    print("---Start of Prompt---")
    print(prompt)
    print("---End of Prompt---")
    
    # Configure the generative AI model
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel('models/gemini-2.0-flash')
    
    # Generate the content
    try:
        print("3. Sending request to Gemini...")
        content = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"image": {
                        "mime_type": "image/jpeg",
                        "data": img
                    }}
                ]
            }]
        }
        print("4. Contents being sent:", content)
        response = model.generate_content([prompt, img])
        print("5. Response received from Gemini")
        return response.text
    except Exception as e:
        print("Error during Gemini request:", str(e))
        return f"Error: {str(e)}"
    response = model.generate_content([prompt, img])
    return response.text

def test_model_range():
    # Test the model with multiple images to verify score distribution
    print("\nTesting model score distribution...")
    test_images = [
        "face.jpg",  # your current test image
        "test_face1.jpg",
        "test_face2.jpg",
        "test_face3.jpg"
    ]
    
    results = []
    for img_path in test_images:
        try:
            score = predict_score(img_path)
            results.append((img_path, score))
            print(f"Image: {img_path}, Score: {score}/5")
        except FileNotFoundError:
            print(f"Warning: Test image {img_path} not found, skipping...")
    
    if results:
        scores = [score for _, score in results]
        print(f"\nScore Statistics:")
        print(f"Number of images tested: {len(scores)}")
        print(f"Score range: {min(scores)}-{max(scores)}")
        print(f"Unique scores: {sorted(set(scores))}")
    
    return len(set(scores)) > 1  # Returns True if we got different scores

if __name__ == "__main__":
    # First test the model's score distribution
    print("Testing model score distribution...")
    model_working = test_model_range()
    
    if not model_working:
        print("\nWarning: Model might not be working as expected - all scores are identical")
    
    # Process the main image
    image_path = "face.jpg"
    print("\nPredicting beauty score for main image...")
    score = predict_score(image_path)
    print("Score =", score)

    print("Asking Gemini for explanation...")
    explanation = get_gemini_explanation(image_path, score)
    print("\n===== Gemini Explanation =====")
    print(explanation)
