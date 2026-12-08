# Movie Plot Similarity

In this project I used NLP to measure how similar movies are based only on their plot summaries. The dataset has the top 100 movies on IMDb, with a plot summary for each one from IMDb and from Wikipedia. I combined the two summaries, turned each plot into a TF-IDF vector, clustered the movies, and used cosine similarity to find the closest movies to a given title.

## Steps

1. Tokenize the plots into sentences and words with NLTK, drop tokens with no letters, and stem the words with the Snowball stemmer
2. Build TF-IDF vectors (1 to 3 word terms, English stop words removed, very rare and very common terms ignored)
3. Group the movies into 5 clusters with k-means
4. Compute the cosine distance between all plots and plot a dendrogram (complete linkage)
5. Recommend the 5 movies with the smallest distance to a chosen title

## Results

Some example recommendations:

| Movie | Most similar plots |
|---|---|
| Braveheart | Gladiator, Gone with the Wind, The Godfather, The Godfather: Part II, The Lord of the Rings: The Return of the King |
| The Godfather | The Godfather: Part II, Goodfellas, Giant, Doctor Zhivago, Gladiator |
| Star Wars | 2001: A Space Odyssey, Raiders of the Lost Ark, Close Encounters of the Third Kind, North by Northwest, The Third Man |
| Rocky | North by Northwest, Tootsie, Raging Bull, Fargo, On the Waterfront |

One of the k-means clusters ended up being almost all war movies (Schindler's List, Lawrence of Arabia, Apocalypse Now, Saving Private Ryan, Platoon...).

In the dendrogram you can see groups of war movies, westerns, sci-fi/adventure and crime movies:

<p align="center"><img src="images/dendrogram.png" width="550" alt="Dendrogram of the movies clustered by plot similarity"></p>

TF-IDF only compares the words used in the plots, not their meaning, so two movies with a similar story told with different words can be missed. Using sentence embeddings or a bigger dataset would probably give better results.

## Running the notebook

```bash
git clone https://github.com/EtafZ/NLP-Project.git
cd NLP-Project
pip install -r requirements.txt
jupyter notebook movie_plot_similarity.ipynb
```

The NLTK tokenizer data is downloaded the first time you run it.

Libraries used: pandas, NLTK, scikit-learn, SciPy, Matplotlib.

## Credits

Based on the DataCamp project "Find Movie Similarity from Plot Summaries", which is also the source of the dataset.
