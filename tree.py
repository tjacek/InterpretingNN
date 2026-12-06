from sklearn.ensemble import RandomForestClassifier
import base,clfs,dataset

def make_forest(path_i):
	data_i=dataset.read_csv(path_i)
	n_samples=len(data_i)
	split_i=base.Split.random(n_samples,p=0.9)
	clf_type=clfs.TYPES["RF"]
	forest=clf_type()
	split_i.fit_clf(data_i,forest)
	for tree_j in forest.get_trees(): 
		print(type(tree_j))


make_forest("uci/data/cmc")