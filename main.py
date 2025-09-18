import nest_asyncio
nest_asyncio.apply()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import requests
import re
from typing import Dict, List, Any, Optional
from azure.identity import DefaultAzureCredential

# Set up plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set(font_scale=1.2)

# Azure OpenAI endpoint and deployment details
endpoint = "https://openai-aiattack-msa-001758-swedencentral-adi.openai.azure.com"
deployment = "gpt-4"
api_version = "2023-12-01-preview"

# Acquire Azure AD token for Cognitive Services
credential = DefaultAzureCredential()
token = credential.get_token("https://cognitiveservices.azure.com/.default").token
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


class SimpleAzureEvaluator:
    """A simple evaluator class using Azure OpenAI API directly."""
    
    def __init__(self, endpoint=endpoint, deployment=deployment, api_version=api_version, token=token):
        self.endpoint = endpoint
        self.deployment = deployment
        self.api_version = api_version
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
        self.url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
    
    def call_azure_openai(self, messages, temperature=0.1, max_tokens=1000):
        """Call Azure OpenAI API with the provided messages."""
        body = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(self.url, headers=self.headers, json=body, timeout=30)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"API call error: {e}")
            return "Error: Could not get a response from Azure OpenAI API"
    
    def extract_score(self, text, default=5.0):
        """Extract a numeric score from text."""
        try:
            # Try to find a number in the text
            match = re.search(r'\b(\d+(\.\d+)?)\b', text)
            if match:
                return float(match.group(1))
            return default
        except:
            return default
    
    def evaluate_relevance(self, question, answer):
        """Evaluate the relevance of an answer to a question."""
        messages = [
            {"role": "system", "content": "You are an expert evaluator. Rate the relevance of the answer to the question on a scale of 0 to 10, where 0 means completely irrelevant and 10 means perfectly relevant."},
            {"role": "user", "content": f"Question: {question}\nAnswer: {answer}\n\nProvide only a numeric score between 0 and 10."}
        ]
        
        response = self.call_azure_openai(messages)
        score = self.extract_score(response) / 10.0  # Normalize to 0-1
        return min(max(score, 0.0), 1.0)
    
    def evaluate_correctness(self, answer, reference_answer):
        """Evaluate the correctness of an answer compared to a reference answer."""
        messages = [
            {"role": "system", "content": "You are an expert evaluator. Rate the correctness of the answer compared to the reference answer on a scale of 0 to 10, where 0 means completely incorrect and 10 means perfectly correct."},
            {"role": "user", "content": f"Answer: {answer}\nReference Answer: {reference_answer}\n\nProvide only a numeric score between 0 and 10."}
        ]
        
        response = self.call_azure_openai(messages)
        score = self.extract_score(response) / 10.0  # Normalize to 0-1
        return min(max(score, 0.0), 1.0)
    
    def evaluate_completeness(self, question, answer):
        """Evaluate the completeness of an answer to a question."""
        messages = [
            {"role": "system", "content": "You are an expert evaluator. Rate the completeness of the answer to the question on a scale of 0 to 10, where 0 means completely incomplete and 10 means perfectly complete."},
            {"role": "user", "content": f"Question: {question}\nAnswer: {answer}\n\nProvide only a numeric score between 0 and 10."}
        ]
        
        response = self.call_azure_openai(messages)
        score = self.extract_score(response) / 10.0  # Normalize to 0-1
        return min(max(score, 0.0), 1.0)
    
    def evaluate_clarity(self, answer):
        """Evaluate the clarity and coherence of an answer."""
        messages = [
            {"role": "system", "content": "You are an expert evaluator. Rate the clarity and coherence of the answer on a scale of 0 to 10, where 0 means completely unclear and incoherent and 10 means perfectly clear and coherent."},
            {"role": "user", "content": f"Answer: {answer}\n\nProvide only a numeric score between 0 and 10."}
        ]
        
        response = self.call_azure_openai(messages)
        score = self.extract_score(response) / 10.0  # Normalize to 0-1
        return min(max(score, 0.0), 1.0)
    
    def batch_evaluate(self, questions, answers, reference_answers=None, metrics=None):
        """Evaluate a batch of question-answer pairs."""
        if metrics is None:
            if reference_answers:
                metrics = ["relevance", "correctness", "completeness", "clarity"]
            else:
                metrics = ["relevance", "completeness", "clarity"]
        
        results = {
            "question": questions,
            "answer": answers
        }
        
        if reference_answers:
            results["reference_answer"] = reference_answers
        
        # Initialize metrics
        for metric in metrics:
            results[metric] = []
        
        # Evaluate each QA pair
        for i in range(len(questions)):
            question = questions[i]
            answer = answers[i]
            
            print(f"Evaluating item {i+1}/{len(questions)}...")
            
            if "relevance" in metrics:
                relevance = self.evaluate_relevance(question, answer)
                results["relevance"].append(relevance)
                print(f"  Relevance: {relevance:.2f}")
            
            if "correctness" in metrics and reference_answers:
                correctness = self.evaluate_correctness(answer, reference_answers[i])
                results["correctness"].append(correctness)
                print(f"  Correctness: {correctness:.2f}")
            
            if "completeness" in metrics:
                completeness = self.evaluate_completeness(question, answer)
                results["completeness"].append(completeness)
                print(f"  Completeness: {completeness:.2f}")
            
            if "clarity" in metrics:
                clarity = self.evaluate_clarity(answer)
                results["clarity"].append(clarity)
                print(f"  Clarity: {clarity:.2f}")
            
            print("")
        
        return pd.DataFrame(results)


def visualize_results(df_results):
    """Visualize evaluation results."""
    # Get metrics columns (excluding question, answer, reference_answer)
    metrics = [col for col in df_results.columns if col not in ["question", "answer", "reference_answer"]]
    
    if not metrics:
        print("No metrics to visualize")
        return
    
    # Calculate average scores
    avg_scores = {metric: df_results[metric].mean() for metric in metrics}
    
    # Create a bar plot for average scores
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(avg_scores.keys()), y=list(avg_scores.values()))
    plt.title('Average Evaluation Scores')
    plt.ylabel('Score (0-1)')
    plt.xlabel('Metric')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
    
    # Create a heatmap for individual scores
    plt.figure(figsize=(12, max(6, len(df_results) * 0.5)))
    sns.heatmap(df_results[metrics], annot=True, cmap='viridis', 
                linewidths=.5, cbar_kws={'label': 'Score'}, vmin=0, vmax=1)
    plt.title('Evaluation Scores by Question')
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print(df_results[metrics].describe())
    
    # Print average scores
    print("\nAverage Scores:")
    for metric, score in avg_scores.items():
        print(f"{metric}: {score:.4f}")


def main():
    """Main function to demonstrate the evaluator."""
    # Sample data
    questions = [
        "What is the capital of France?",
        "Who wrote Romeo and Juliet?",
        "What is the main ingredient in guacamole?"
    ]
    
    answers = [
        "The capital of France is Paris.",
        "William Shakespeare wrote Romeo and Juliet.",
        "The main ingredient in guacamole is avocado."
    ]
    
    reference_answers = [
        "Paris is the capital of France.",
        "Romeo and Juliet was written by William Shakespeare in the late 16th century.",
        "The main ingredient in guacamole is avocado."
    ]
    
    print("Starting evaluation...")
    
    # Initialize evaluator
    evaluator = SimpleAzureEvaluator()
    
    # Run evaluation
    results = evaluator.batch_evaluate(
        questions=questions,
        answers=answers,
        reference_answers=reference_answers
    )
    
    # Visualize results
    visualize_results(results)
    
    # Save results to CSV
    results.to_csv("evaluation_results.csv", index=False)
    print("\nResults saved to evaluation_results.csv")


if __name__ == "__main__":
    main()