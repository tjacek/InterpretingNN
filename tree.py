import numpy as np
from sklearn.ensemble import RandomForestClassifier
import base,clfs,dataset

class Forest(object):
	def __init__(self,trees):
		self.trees=trees
    
	def __getitem__(self,i):
		return self.trees[i]

	@classmethod
	def make(cls,path):
		data=dataset.read_csv(path)
		n_samples=len(data)
		split=base.Split.random(n_samples,p=0.9)
		clf_type=clfs.TYPES["RF"]
		clf=clf_type()
		split.fit_clf(data,clf)
		trees=[ TreeAdapter(tree_j.tree_)
		          for tree_j in clf.get_trees()] 
		return cls(trees)

	def all_paths(self):
		paths=PathGroup()
		for tree_i in self.trees:
			paths+=tree_i.paths()
		return paths

class TreeAdapter(object):
	def __init__( self,
		          raw_tree):
		self.raw_tree=raw_tree
		self.parents_=None
    
	def __len__(self):
		return len(self.raw_tree.feature)
	
	def feat(self,i):
		return self.raw_tree.feature[i]

	@property
	def parents(self):
		if self.parents_ is None:
			left = self.raw_tree.children_left
			right = self.raw_tree.children_right
			parents = np.full(len(self), -1, dtype=int)  
			inner = np.flatnonzero(left >= 0)             
			parents[left[inner]] = inner
			parents[right[inner]] = inner
			self.parents_ = parents
		return self.parents_
    
	def leafs(self):
		return np.flatnonzero(self.raw_tree.children_left < 0)

	def paths(self):
		parents = self.parents.tolist()  
		result = []
		for leaf in self.leafs().tolist():
			path = []
			i = leaf
			while i != -1:
				path.append(i)
				i = parents[i]
			result.append(LeafPath(path)) 
		return result

class PathGroup(list):
	def n_unique(self):
		return [len(path_i.unique ) 
	                for path_i in self]

class LeafPath(object):
	def __init__( self,
		          nodes,
		          feats):
		self.nodes=nodes
		self.feats=feats
		self._unique=None

	@property
	def unique(self):
		if(self._unique is None):
			self._unique=set(self.nodes)
		return self._unique

	@classmethod
	def make(cls,nodes,tree):
		feats=[tree.feat(i) for i in nodes]
		return cls(nodes,tree)

forest=Forest.make("uci/data/cmc")
paths=forest.all_paths()
print( paths.n_unique() )