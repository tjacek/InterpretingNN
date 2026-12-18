import numpy as np
from sklearn.ensemble import RandomForestClassifier
from itertools import combinations  
import base,clfs,dataset

class Forest(object):
	def __init__( self,
				  trees,
				  n_feats):
		self.trees=trees
		self.n_feats=n_feats
    
	def __getitem__(self,i):
		return self.trees[i]

	def matrix(self):
		pairs = combinations(range(self.n_feats), 2)
		matrix=np.zeros((self.n_feats,self.n_feats))
		paths=self.all_paths()
		for i,j in pairs:
			count=0
			for path_k in paths:
				if( path_k.check(i,j)):
					count+=1
			matrix[i][j]=count
			matrix[j][i]=count
		matrix/=len(paths)
		return matrix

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
		return cls(trees,data.dim())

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
#			print(tree_i.cat())
			print(self.cat(leaf))
			path = []
			i = leaf
			while i != -1:
				path.append(i)
				i = parents[i]
			result.append(LeafPath.make(path,self)) 
		return result

	def cat(self,i):
		value = self.raw_tree.value[i]
		return np.argmax(value[0])

class PathGroup(list):
	def n_unique(self):
		return [len(path_i.unique ) 
	                for path_i in self]

class LeafPath(object):
	def __init__( self,
		          nodes,
		          feats,
		          cat=None):
		self.nodes=nodes
		self.feats=feats
		self.cat=cat
		self._unique=None

	def check(self,i,j):
		return ( i in self.unique and 
				 j in self.unique)

	@property
	def unique(self):
		if(self._unique is None):
			self._unique=set(self.feats)
		return self._unique

	@classmethod
	def make(cls,nodes,tree):
		feats=[tree.feat(i) for i in nodes]
		return cls(nodes,feats)

forest=Forest.make("uci/data/cmc")
forest.matrix() 