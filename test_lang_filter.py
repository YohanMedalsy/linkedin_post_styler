import pandas as pd
from langdetect import detect_langs, detect
import os

def test_filter():
    print("Loading dataset...")
    df = pd.read_csv('../Dataset - Advocacy Agent - EU_Data.csv')
    
    print(f"Total posts: {len(df)}")
    
    # Sample some posts to test
    # We want to see what scores Spanish/Mixed posts get vs English posts
    
    results = []
    
    for i, row in df.iterrows():
        text = str(row['post_content'])
        try:
            langs = detect_langs(text)
            simple_lang = detect(text)
            
            # Check for Spanish
            has_spanish = any(l.lang == 'es' for l in langs)
            english_score = next((l.prob for l in langs if l.lang == 'en'), 0.0)
            
            results.append({
                'id': row['advocate_id'],
                'text_snippet': text[:100].replace('\n', ' '),
                'langs': str(langs),
                'simple': simple_lang,
                'en_score': english_score,
                'has_es': has_spanish
            })
        except Exception as e:
            pass

    # Convert to DF for analysis
    res_df = pd.DataFrame(results)
    
    print("\n--- SPANISH/MIXED POSTS (detected 'es') ---")
    spanish = res_df[res_df['has_es'] == True]
    print(spanish[['text_snippet', 'langs', 'simple']].head(10))
    
    print("\n--- ENGLISH POSTS (en_score > 0.99) ---")
    english = res_df[res_df['en_score'] > 0.99]
    print(english[['text_snippet', 'langs']].head(5))
    
    print("\n--- BORDERLINE POSTS (0.5 < en_score < 0.9) ---")
    borderline = res_df[(res_df['en_score'] > 0.5) & (res_df['en_score'] < 0.9)]
    print(borderline[['text_snippet', 'langs']].head(10))

if __name__ == "__main__":
    test_filter()
