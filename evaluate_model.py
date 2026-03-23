import re
from typing import List, Dict
from qa_engine import CampusQASystem


def normalize_answer(answer: str) -> str:
    """Remove articles, punctuation, and normalize whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
        return ''.join(ch if ch not in exclude else ' ' for ch in text)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(answer))))


def exact_match(prediction: str, ground_truth: str) -> int:
    """Calculate Exact Match (1 if normalized strings match, 0 otherwise)."""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Calculate F1 score at token level."""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    
    common_tokens = set(pred_tokens) & set(truth_tokens)
    
    if len(common_tokens) == 0:
        return 0.0
    
    precision = len(common_tokens) / len(pred_tokens) if len(pred_tokens) > 0 else 0.0
    recall = len(common_tokens) / len(truth_tokens) if len(truth_tokens) > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1


def evaluate_model():
    """Evaluate the QA system on test cases."""
    qa_system = CampusQASystem()
    
    # Test cases with ground truth answers from campus_policies.txt
    test_cases: List[Dict[str, str]] = [
        {
            "question": "What is the minimum attendance required for exams?",
            "context": qa_system.context,
            "true_answer": "75%"
        },
        {
            "question": "How many books can a student borrow from the library?",
            "context": qa_system.context,
            "true_answer": "4 books"
        },
        {
            "question": "What is the hostel in-time on weekends?",
            "context": qa_system.context,
            "true_answer": "10:30 PM"
        },
        {
            "question": "What is the fine for late library returns?",
            "context": qa_system.context,
            "true_answer": "Rs. 5 per day per book"
        },
        {
            "question": "What CGPA is needed for a merit scholarship?",
            "context": qa_system.context,
            "true_answer": "9.0 or above"
        }
    ]
    
    results = []
    total_em = 0.0
    total_f1 = 0.0
    
    print("\n" + "="*80)
    print("EXTRACTIVE QA SYSTEM EVALUATION")
    print("="*80 + "\n")
    
    for idx, test_case in enumerate(test_cases, 1):
        question = test_case["question"]
        true_answer = test_case["true_answer"]
        
        # Get prediction from model
        prediction = qa_system.ask(question)
        pred_answer = prediction.answer
        
        # Calculate metrics
        em = exact_match(pred_answer, true_answer)
        f1 = f1_score(pred_answer, true_answer)
        
        total_em += em
        total_f1 += f1
        
        results.append({
            "question": question,
            "predicted": pred_answer,
            "ground_truth": true_answer,
            "em": em,
            "f1": f1
        })
        
        print(f"Test Case #{idx}")
        print(f"Question:      {question}")
        print(f"Ground Truth:  {true_answer}")
        print(f"Predicted:     {pred_answer}")
        print(f"Exact Match:   {em} ({em*100:.1f}%)")
        print(f"F1 Score:      {f1:.4f}")
        print("-" * 80 + "\n")
    
    # Calculate averages
    num_cases = len(test_cases)
    avg_em = total_em / num_cases
    avg_f1 = total_f1 / num_cases
    
    print("="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total Test Cases:    {num_cases}")
    print(f"Average EM Score:    {avg_em:.4f} ({avg_em*100:.2f}%)")
    print(f"Average F1 Score:    {avg_f1:.4f}")
    print("="*80 + "\n")
    
    return results, avg_em, avg_f1


if __name__ == "__main__":
    evaluate_model()
    