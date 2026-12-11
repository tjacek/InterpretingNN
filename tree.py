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

class TreeAdapter(object):
	def __init__( self,
		          raw_tree):
		self.raw_tree=raw_tree
		self.parents_=None
    
	def __len__(self):
		return len(self.raw_tree.feature)
	
	def left(self,i):
		return self.raw_tree.children_left[i]
	
	def right(self,i):
		return self.raw_tree.children_right[i]
	
	@property
	def parents(self):
		if(self.parents_ is None):
			n_nodes=len(self)
			self.parents_= -2*np.ones((n_nodes,),dtype=int)
			for i in range(n_nodes):
				left_i=self.raw_tree.children_left[i]
				right_i=self.raw_tree.children_right[i]
				print(left_i)
				print(right_i)
				if(left_i<0 or right_i <0):
					self.parents_[i]= -1
					continue
				self.parents_[left_i]=  i
				self.parents_[right_i]= i
		return self.parents_

	def paths(self):
		return self.paths_iter(0)

	def paths_iter(self,i):
		if( self.left(i)<0 or 
			self.right(i)<0):
			return [[i]]
		left_paths=self.paths_iter(self.left(i))
		right_paths=self.paths_iter(self.right(i))
		paths=left_paths+right_paths
		return [ path_j+[i] for path_j in paths
					if(not path_j is None)]

	def leafs(self):
		for i in range(len(self)):
			if( ( self.raw_tree.children_left[i]== -1) and 
					(self.raw_tree.children_right[i]== -1)):
				yield i


forest=Forest.make("uci/data/cmc")
print( forest[0].parents)