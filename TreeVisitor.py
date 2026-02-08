from abc import ABC, abstractmethod
from Node import Parent
import logging

class TreeVisitor(ABC):
    @abstractmethod
    def visit_parent(self, parent):
        pass

    @abstractmethod
    def visit_leaf(self, leaf):
        pass


class PrintVisitor(TreeVisitor):
    def __init__(self, depth):
        self.depth = depth

    def visit_parent(self, parent):
        print('\t' * (self.depth-1) + "parent, feature index " + str(parent.feature_index) + ", threshold " + str(parent.threshold))

        logging.debug("left:")
        logging.debug(isinstance(parent.left_child, Parent))

        self.depth += 1

        parent.left_child.accept_visitor(self)

        logging.debug("left:")
        logging.debug(isinstance(parent.left_child, Parent))

        parent.right_child.accept_visitor(self)

        self.depth -= 1


    def visit_leaf(self, leaf):
        print('\t' * (self.depth-1) + "leaf, label " + str(leaf.value))


class FeatureImportanceVisitor(TreeVisitor):
    def __init__(self,occurences):
        self.occurences = occurences

    def visit_parent(self, parent):
        feature_index = parent.feature_index
        self.occurences[feature_index] += 1

        parent.left_child.accept_visitor(self)

        parent.right_child.accept_visitor(self)

    @classmethod
    def visit_leaf(self,leaf):
        pass
