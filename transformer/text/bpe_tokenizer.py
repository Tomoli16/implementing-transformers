from collections import defaultdict

class BPETokenizer:
    def __init__(self):
        self.vocab = set()
        self.merges = {}  # pair -> rank/priority

    def _get_stats(self, word_counts):
        """
        Compute frequency of adjacent pairs in the current word segmentation.
        word_counts: dict { tuple(tokens): frequency }
        """
        pairs = defaultdict(int)
        for word_tuple, freq in word_counts.items():
            for i in range(len(word_tuple) - 1):
                pairs[word_tuple[i], word_tuple[i+1]] += freq
        return pairs

    def _merge_vocab(self, pair, word_counts):
        """
        Apply the merge of 'pair' to all words in word_counts.
        pair: tuple (token1, token2)
        """
        new_word_counts = {}
        bigram = pair
        replacement = "".join(pair)
        for word_tuple, freq in word_counts.items():
            new_tuple = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and word_tuple[i] == bigram[0] and word_tuple[i+1] == bigram[1]:
                    new_tuple.append(replacement)
                    i += 2
                else:
                    new_tuple.append(word_tuple[i])
                    i += 1
            new_word_counts[tuple(new_tuple)] = freq
        return new_word_counts

    def train(self, corpus: list[str], vocab_size: int):
        """
        Train the BPE tokenizer on a corpus.
        corpus: list of sentences
        vocab_size: target vocabulary size
        """
        # 1. Pre-tokenize and build initial word counts
        word_counts = defaultdict(int)
        for sentence in corpus:
            words = sentence.split()
            for word in words:
                # Basic char split
                word_tuple = tuple(list(word))
                word_counts[word_tuple] += 1

        # 2. Build base vocabulary (unique characters)
        self.vocab = set()
        for word_tuple in word_counts.keys():
            for char in word_tuple:
                self.vocab.add(char)
        
        # 3. Iteratively merge until vocab_size is reached
        # We start with len(self.vocab) tokens.
        # We perform (vocab_size - len(self.vocab)) merges.
        
        rank = 0
        while len(self.vocab) < vocab_size:
            pairs = self._get_stats(word_counts)
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Record merge
            self.merges[best_pair] = rank
            rank += 1
            
            # Add to vocab
            new_token = "".join(best_pair)
            self.vocab.add(new_token)
            
            # Apply merge to stats
            word_counts = self._merge_vocab(best_pair, word_counts)

    def tokenize(self, text: str) -> list[str]:
        """
        Tokenize a text using the trained BPE merges.
        """
        words = text.split()
        tokens = []
        
        for word in words:
            word_tuple = tuple(list(word))
            
            while True:
                # Find all possible pairs in current word
                pairs = set()
                for i in range(len(word_tuple) - 1):
                    # Only consider pairs that are in our learned merges
                    pair = (word_tuple[i], word_tuple[i+1])
                    if pair in self.merges:
                        pairs.add(pair)
                
                if not pairs:
                    break
                
                # Choose the one with the lowest rank (earliest merge)
                best_pair = min(pairs, key=lambda p: self.merges[p])
                
                # Apply this merge to the word tuple
                new_tuple = []
                i = 0
                while i < len(word_tuple):
                    if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i+1]) == best_pair:
                        new_tuple.append("".join(best_pair))
                        i += 2
                    else:
                        new_tuple.append(word_tuple[i])
                        i += 1
                word_tuple = tuple(new_tuple)
            
            tokens.extend(word_tuple)
            
        return tokens
