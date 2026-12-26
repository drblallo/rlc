# collections.graph

Directed graphs whose nodes and edges have labels. Do not use it yet:
`get_size_outgoing` returns the id of the node, and `remove_node` can abort
the program.

```rlc
import collections.graph
```

It also imports [`collections.vector`](../collections/vector.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/collections/graph.rl)

## Edge

```rlc
cls<EdgeLabel> Edge
```

### Methods of Edge

```rlc
fun get_target_id() -> Int
fun get_source_id() -> Int
fun get_label() -> ref EdgeLabel
```

## Node

```rlc
cls<NodeLabel, EdgeLabel> Node
```

### Methods of Node

```rlc
fun add_edge(Node<NodeLabel, EdgeLabel> other)
fun add_edge(Node<NodeLabel, EdgeLabel> other, EdgeLabel label)
fun get_outgoing(
    Int index
) -> ref Edge<EdgeLabel> {index < self._outgoings.size(), 0 <= index}
fun get_size_outgoing() -> Int
fun get_size_incomming() -> Int
fun get_incomming(Int index) -> Int
fun get_label() -> ref NodeLabel
fun get_id() -> Int
```

## Graph

```rlc
cls<NodeLabel, EdgeLabel> Graph
```

### Methods of Graph

```rlc
fun add_node(Node<NodeLabel, EdgeLabel> n)
fun add_node()
fun remove_edge(Node<NodeLabel, EdgeLabel> node, Int edge_id)
fun erase_outgoing_edges(Node<NodeLabel, EdgeLabel> n)
fun erase_incomming_edges(Node<NodeLabel, EdgeLabel> n)
fun remove_node(Node<NodeLabel, EdgeLabel> n)
fun get_node(Int node_id) -> ref Node<NodeLabel, EdgeLabel>
fun get_nodes_size() -> Int
fun add_node(Int source, Int to)
fun add_node(Node<NodeLabel, EdgeLabel> source, Node<NodeLabel, EdgeLabel> to)
fun get_size_successors(Node<NodeLabel, EdgeLabel> n) -> Int
fun get_successors(
    Node<NodeLabel, EdgeLabel> n,
    Int index_successor
) -> Node<NodeLabel, EdgeLabel>
fun get_size_predecessors(Node<NodeLabel, EdgeLabel> n) -> Int
fun get_predecessor(
    Node<NodeLabel, EdgeLabel> n,
    Int index_successor
) -> Node<NodeLabel, EdgeLabel>
```
