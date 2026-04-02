import os
import csv
import math
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from rapidfuzz import process

from pose_format import Pose

class SimplePoseLookup:
    """
    Simplified gloss-to-pose lookup for Pakistan Sign Language.
    No caching, backup languages, or multi-language support.
    Primary purpose: Look up pose files for input glosses.
    """
    
    def __init__(self, csv_path: str, pose_directory: str):
        """
        Initialize the lookup system.
        
        Args:
            csv_path: Path to the CSV file containing gloss mappings
            pose_directory: Directory containing the .pose files
        """
        self.pose_directory = pose_directory
        self.words_index = defaultdict(list)
        self.glosses_index = defaultdict(list)
        
        # Load CSV and build indices
        self._load_csv(csv_path)
        
    def _load_csv(self, csv_path: str):
        """Load CSV file and build lookup indices."""
        print(f"Loading CSV from: {csv_path}")
        
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            row_count = 0
            
            for row in reader:
                # Normalize the lookup keys to lowercase
                word_key = row['words'].lower().strip()
                gloss_key = row['glosses'].lower().strip()
                
                entry = {
                    'path': row['path'],
                    'term': row['words'],
                    'gloss': row['glosses'],
                    'start': int(row['start']),
                    'end': int(row['end']),
                    'priority': int(row['priority'])
                }
                
                # Index by words
                self.words_index[word_key].append(entry)
                
                # Index by glosses (if different from words)
                if gloss_key != word_key:
                    self.glosses_index[gloss_key].append(entry)
                
                row_count += 1
        
        print(f"Loaded {row_count} entries")
        print(f"Words indexed: {len(self.words_index)}")
        print(f"Glosses indexed: {len(self.glosses_index)}")
    
    def _read_pose(self, pose_path: str) -> Pose:
        """Read a pose file from disk."""
        full_path = os.path.join(self.pose_directory, pose_path)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Pose file not found: {full_path}")
        
        with open(full_path, 'rb') as f:
            return Pose.read(f.read())
    
    def _extract_pose_segment(self, pose: Pose, start: int, end: int) -> Pose:
        """
        Extract a segment from a pose based on start and end times.
        
        Args:
            pose: The full pose object
            start: Start time in milliseconds
            end: End time in milliseconds (0 or -1 for full clip)
        
        Returns:
            Pose segment
        """
        # If using full clip
        if end <= 0:
            return pose
        
        # Calculate frame indices
        frame_time = 1000 / pose.body.fps
        start_frame = math.floor(start / frame_time)
        end_frame = math.ceil(end / frame_time)
        
        return Pose(pose.header, pose.body[start_frame:end_frame])
    
    def _get_best_entry(self, entries: List[Dict], search_term: str) -> Dict:
        """
        Select the best entry from multiple matches.
        
        Args:
            entries: List of matching entries
            search_term: The original search term
        
        Returns:
            Best matching entry
        """
        if not entries:
            raise ValueError("No entries provided")
        
        # Sort by priority (lower is better)
        entries = sorted(entries, key=lambda x: x['priority'])
        
        # Try exact match first (case-insensitive)
        search_lower = search_term.lower()
        for entry in entries:
            if entry['term'].lower() == search_lower or entry['gloss'].lower() == search_lower:
                return entry
        
        # Return highest priority entry
        return entries[0]
    
    def lookup(self, term: str) -> Pose:
        """
        Look up a pose for a given word or gloss.
        
        Args:
            term: Word or gloss to look up
        
        Returns:
            Pose object
        
        Raises:
            FileNotFoundError: If no pose is found for the term
        """
        term_lower = term.lower().strip()
        
        # Try words index first
        if term_lower in self.words_index:
            entries = self.words_index[term_lower]
            entry = self._get_best_entry(entries, term)
            
            pose = self._read_pose(entry['path'])
            return self._extract_pose_segment(pose, entry['start'], entry['end'])
        
        # Try glosses index
        if term_lower in self.glosses_index:
            entries = self.glosses_index[term_lower]
            entry = self._get_best_entry(entries, term)
            
            pose = self._read_pose(entry['path'])
            return self._extract_pose_segment(pose, entry['start'], entry['end'])
        
         
        best_match = process.extractOne(
            term_lower,
            list(self.words_index.keys())
        )

        if best_match and best_match[1] > 80:  # similarity score
            matched_key = best_match[0]
            entry = self._get_best_entry(self.words_index[matched_key], matched_key)
            pose = self._read_pose(entry['path'])
            return self._extract_pose_segment(pose, entry['start'], entry['end'])
        
        raise FileNotFoundError(f"No pose found for term: {term}")
        
    def lookup_sequence(self, terms: List[str]) -> List[Pose]:
        """
        Look up poses for a sequence of words/glosses.
        
        Args:
            terms: List of words or glosses
        
        Returns:
            List of Pose objects (skips terms that aren't found)
        """
        poses = []
        not_found = []
        
        for term in terms:
            term = term.strip()
            if not term:
                continue
            
            try:
                pose = self.lookup(term)
                poses.append(pose)
                print(f"✓ Found: {term}")
            except FileNotFoundError:
                not_found.append(term)
                print(f"✗ Not found: {term}")
        
        if not_found:
            print(f"\nWarning: {len(not_found)} term(s) not found: {', '.join(not_found)}")
        
        if len(poses) == 0:
            raise Exception(f"No poses found for any terms in sequence: {terms}")
        
        return poses
    
    def lookup_sentence(self, sentence: str) -> List[Pose]:
        """
        Look up poses for a sentence by splitting into words.
        
        Args:
            sentence: Input sentence
        
        Returns:
            List of Pose objects
        """
        words = sentence.split()
        return self.lookup_sequence(words)
    
    def get_available_terms(self) -> Dict[str, List[str]]:
        """
        Get all available terms in the lookup system.
        
        Returns:
            Dictionary with 'words' and 'glosses' lists
        """
        return {
            'words': sorted(self.words_index.keys()),
            'glosses': sorted(self.glosses_index.keys())
        }
    
    def search_terms(self, query: str) -> List[str]:
        """
        Search for terms matching a query string.
        
        Args:
            query: Search query
        
        Returns:
            List of matching terms
        """
        query_lower = query.lower()
        matches = []
        
        # Search in words
        for word in self.words_index.keys():
            if query_lower in word:
                matches.append(word)
        
        # Search in glosses
        for gloss in self.glosses_index.keys():
            if query_lower in gloss:
                gloss_original = self.glosses_index[gloss][0]['gloss']
                if gloss_original.lower() not in matches:
                    matches.append(gloss_original.lower())
        
        return sorted(set(matches))


# Example usage and testing
def main():
    """Example usage of the SimplePoseLookup class."""
    
    # Configuration
    CSV_PATH = "psl_lookup.csv"  # Update with your CSV path
    POSE_DIR = "poses"            # Update with your pose directory
    
    # Initialize lookup system
    print("=" * 60)
    print("Pakistan Sign Language - Simple Gloss-to-Pose Lookup")
    print("=" * 60)
    
    lookup = SimplePoseLookup(csv_path=CSV_PATH, pose_directory=POSE_DIR)
    
    # Example 1: Single word lookup
    print("\n--- Example 1: Single Word Lookup ---")
    try:
        pose = lookup.lookup("airplane")
        print(f"Found pose for 'airplane'")
        print(f"Pose shape: {pose.body.data.shape}")
        print(f"Duration: {len(pose.body.data)} frames at {pose.body.fps} fps")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    
    # Example 2: Sequence lookup
    print("\n--- Example 2: Sequence Lookup ---")
    try:
        sequence = ["airplane", "arrival"]
        poses = lookup.lookup_sequence(sequence)
        print(f"Found {len(poses)} poses for sequence")
    except Exception as e:
        print(f"Error: {e}")
    
    # Example 3: Sentence lookup
    print("\n--- Example 3: Sentence Lookup ---")
    try:
        sentence = "airplane arrival"
        poses = lookup.lookup_sentence(sentence)
        print(f"Found {len(poses)} poses for sentence")
    except Exception as e:
        print(f"Error: {e}")
    
    # Example 4: Search terms
    print("\n--- Example 4: Search Terms ---")
    matches = lookup.search_terms("air")
    print(f"Terms matching 'air': {matches}")
    
    # Example 5: List available terms
    print("\n--- Example 5: Available Terms ---")
    available = lookup.get_available_terms()
    print(f"Total words: {len(available['words'])}")
    print(f"Total glosses: {len(available['glosses'])}")
    print(f"First 5 words: {available['words'][:5]}")

