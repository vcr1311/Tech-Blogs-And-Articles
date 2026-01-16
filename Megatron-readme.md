# Megatron

Everyone fears him, yet no one can leave him. —The Godfather

As its name suggests, Megatron is like Megatron—powerful yet difficult to control. No one can escape Megatron's grasp. In this article, we will only briefly touch upon the basic characteristics of Megatron and focus on analyzing its use in the RL framework.

Historically, Megatron consisted of three articles that described the important features of each of the three stages of Megatron's development. However, the features of Megatron have naturally become much richer than those described in these papers, and Megatron itself has evolved into several versions: Megatron, Megatron-Core, M-Bridge, and Nemotron.

- [Tensor parallelism](https://arxiv.org/pdf/1909.08053)
- [3D Parallelism](https://arxiv.org/pdf/2104.04473)
- [activation recomputation](https://arxiv.org/pdf/2205.05198)

Let's introduce some of the key features of Megatron.

## 3D Parallelism

Megatron achieves fusion of 3D parallelism to support massive-scale training on thousands of GPUs:

1. Tensor Parallelism (TP)


2. Pipeline Parallelism (PP)

The model's different layers are divided into multiple stages, with each GPU or GPU group responsible for a portion of the layers. Multiple micro-batches are executed using pipeline scheduling, improving computational utilization. The `--pipeline-model-parallel-size` configuration can be used, and interleaved virtual pipelines can be enabled to further enhance overlap capabilities.

3. Data Parallelism (DP)

Model copies are replicated across multiple workers, and different samples are distributed. Gradients are synchronized through gradient all-reduce. Megatron's DP also supports a ZeRO-like distributed optimizer, and the use of `--use-distributed-optimizer` and `--overlap-grad-reduce` controls whether to use ZeRO.

## Megatron-Core

Building upon Megatron-LM, NVIDIA introduced Megatron-Core. Like TRT-LLM, Megatron-Core boasts top-tier performance and the much-criticized ease of use. In practical experience, FSDP still performs well with dense models below 100 bytes; however, for models above 100 bytes and MOE, Megatron is unique. NVIDIA's initial experiments showed that after a certain degree of sacling up, Megatron-Core exhibited remarkable superlinear scalability, increasing MFU from 41% of the smallest model to 47% of the largest, which is quite impressive. This is understandable; while larger training scales mean higher network communication intensity, GEMM (matrix multiplication operations) can allocate a larger share of computational demands. Increasing the GEMM size leads to higher arithmetic strength and execution efficiency, and may also increase overall hardware utilization.

Megatron-Core further supports the following features:

1. Context Parallelism (CP)

Further segmenting the model along the token sequence dimension is suitable for long-context training tasks (such as Mamba, Llama 3 128k tokens).

2. MoE, EP

It supports optimization mechanisms such as Token-Level MoE routing, expert load balancing, GroupedGEMM, and Token Drop.

3. Checkpoint Format Conversion

It supports conversion between multiple model formats such as legacy/core/llama_mixtral, and enables checkpoint loading and conversion across TP/PP dimensions through `torch.dist`.

4. Modular API Design

Megatron-Core provides modularly built components such as `GPTModel` and `TransformerConfig`, which to some extent optimizes the original pain point of coupling with the model. However, the problem is still quite serious.

| Features | MCore MoE | DeepSpeed ​​|
|------------------------------------------|----------------|------------------|
| **Architecture (Arch)** | | |
| Token dropless MoE (dMoE) | Supported | Not supported |
| Token drop MoE | Coming soon | Partial support (Top-1/2) |
| | | |
| **MoE Router** | | |
| Top-K | Supported | Partially supported (Top-1/2) |
| | | |
**MoE Load Balancing** | | |
| Z-loss | Supported | Not supported |
| Load balancing loss | Supported | Supported |
Sinkhorn | Supported | Not Supported
| | | |
| **Parallelism** | | |
| EP (Expert Parallel) | Supported | Supported |
| TP & SP (Tensor Parallelism + Sequence Parallelism) | Supported | Partially supported (TP only) |
| DP (Data Parallelism) | Supported | Supported |
| PP (Pipeline Parallel) | Supported | Not Supported |
| CP (Context Parallelism) | Coming Soon | Not Supported |
Support for complex hybrid parallelism (e.g., TP+EP+DP+PP) | Supported | Not supported |
Distributed MoE Optimizer | Supported | Not Supported
| | | |
Training Utilities | | |
| ZeRO-3 | Support | Support |
| General Checkpoint Conversion Tool (Supports HF Format) | Supported | Not Supported |
MoE Distributed Checkpoint | Supported | Not Supported
| | | |
Kernel Fusion | | |
| GroupedGEMM | Supported | Not Supported |
| Token (un)permutation | Supported | Not supported |
Sinkhorn | Supported | Not Supported
| | | |
| **Training Accuracy (Training Dtype)** | | |
| BF16 | Support | Support |
| FP16 | Support | Support |

## 3D Parallelism

### TP

Megatron partitions the linear layer parameters within a single Transformer layer dimensionally (e.g., MLP weights, attention heads) and distributes them across multiple GPUs for execution, thus avoiding parameter explosion on a single GPU. Megatron enables TP by default via `--tensor-model-parallel-size`, and during execution, it uses all-gather and reduce-scatter for cross-GPU communication. In TP, each GPU retains only a portion of a tensor, and aggregation operations are triggered only when certain operators require the complete tensor; otherwise, only the activations after passing through this tensor are aggregated.

Within a TP group, to ensure data consistency, only one process loads model parameters from disk, while other processes obtain the same data through broadcast operations, thus ensuring parameter consistency within the group. The same principle applies to Verl, for example [here](https://github.com/volcengine/verl/blob/fcb1e191b758cadd3f45bb9d3ee815d979f4a1ec/verl/models/mcore/loader.py#L85); loading complete parameters on rank0 -> splitting according to the TP strategy -> broadcasting the splits.

Interestingly, we know that FSDP also has a similar splitting mechanism to TP, but FSDP needs to aggregate the entire weights when performing forwarding calculations, while TP does not. Here, we will dedicate some space to discussing the differences between TP, FSDP1, and FSDP2 in a question-and-answer format; readers who are not interested can skip this section.

**Question 1:** What are the fundamental differences in the core design concepts of TP, FSDP1, and FSDP2?

TP was created for computing, while FSDP was created for storage.

TP's design philosophy is Sharding for Computation. TP aims to decompose excessively large mathematical operations (such as `Y = XW`) across multiple GPUs for collaborative execution. All its design elements, such as row/column partitioning weights, strictly adhere to mathematical laws to ensure parallel computation, focusing on the individual operator level. We will see later how TP cleverly maintains mathematical correctness through alternating partitioning. It's important to emphasize that TP is highly intrusive towards the model to ensure rigorous mathematical correctness.

FSDP1 (Legacy FSDP, derived from FairScale) is based on the philosophy of "Shard for Storage." Its goal is to solve the problem that a single GPU cannot store all the parameters of a model. It distributes the storage burden across all GPUs by flattening all the parameters of a module into a single, massive, contiguous tensor (`FlatParameter`), and then sharding this massive tensor. While it focuses on the model module level, its operation is relatively coarse. However, this also makes FSDP's code implementation simpler and less intrusive to the model.

FSDP2 (Native FSDP, native PyTorch) shares the same philosophy as FSDP1, focusing on partitioning for storage. However, it has evolved with a more refined implementation strategy. It abandons the overall `FlatParameter` approach, instead independently partitioning each parameter (Per-Parameter) within a module. This results in finer-grained operations, greater flexibility, and higher efficiency. Its focus is on the individual parameter level. However, like FSDP1, FSDP2 requires multiple AllGather communications to obtain the complete parameters of each module, leading to significant communication overhead.

**Question 2:** Taking a 4-layer MLP as an example, what are the differences in the specific implementation of parameter splitting among these three?

The differences are quite significant, manifested in the structure, granularity, and method of segmentation. We assume the parameters for the four layers are `W1, W2, W3, W4`:

TP performs structured partitioning. It alternates between mathematically meaningful partitioning of the weights. `W1`: partition by **column** $\rightarrow W_1 = [W_{1,0} | W_{1,1} | W_{1,2} | W_{1,3}]$, `W2`: partition by **row** $\rightarrow W_2 = \begin{bmatrix} W_{2,0} \\ W_{2,1} \\ W_{2,2} \\ W_{2,3} \end{bmatrix}$, `W3`, `W4`... and so on.

FSDP1 (Legacy) performs coarse-grained flattening. It does the following: it concatenates `W1, W2, W3, W4` into a long strip in memory, treats it as a single `FlatParameter`, and then divides it into four equal parts. Therefore, GPU 0 might hold the latter half of `W1` and the first half of `W2`.

FSDP2 (Native) performs fine-grained, independent partitioning. It operates independently on each parameter. The `W1` tensor is partitioned into 4 pieces, with each GPU holding 1/4. The `W2` tensor is partitioned into 4 pieces, with each GPU holding 1/4. The same applies to `W3` and `W4`. Therefore, GPU 0 precisely holds the 0th piece of `W1`, the 0th piece of `W2`, the 0th piece of `W3`, and so on...

* **Question 3:** Why can TP perform "calculation before aggregation," while FSDP must perform "aggregation before calculation"? What are the differences in the "aggregation" process between FSDP1 and FSDP2?

This depends on whether their respective segmentation methods support direct computation.

TP's "compute first, then aggregate" partitioning follows mathematical rules, allowing computation to be performed directly on the partitions. For example, in column-parallel processing, $Y = XW = X[W_0|W_1] = [XW_0|XW_1]$. GPU 0 computes $XW_0$, and GPU 1 computes $XW_1$; their results naturally become two partitions of the final output $Y$. Here, "aggregation" refers to aggregating partial results through `All-Reduce` in the row-parallel layer, but the computation does indeed occur on the partitions.

FSDP's "gather-then-compute" partitioning is purely for storage purposes; the partitions do not have any direct mathematical meaning for computation. For example, GPU 0 only holds 1/4 of the rows of $W_1$, and it cannot compute any meaningful result from this data and the input $X$ alone. Therefore, it must temporarily assemble the complete $W_1 locally via "All-Gather" communication before computation.

Even so, FSDP2's aggregation is still more granular than FSDP1. For example, when `Linear1` needs to be computed, FSDP1 triggers an `All-Gather` on the entire `FlatParameter` containing `W1, W2, W3, W4`. This leads to unnecessary communication (compiling `W1` but aggregating `W2, W3, W4`) and higher memory spikes. FSDP2, on the other hand, only triggers an `All-Gather` on the single parameter `W1`. The communication is more precise, the data volume is smaller, and it is easier to pipeline overlap with the computation, hiding communication latency.

**Question 4:** What is the significance of TP using alternating column parallelism and row parallelism?

By alternating between row-parallel and column-parallel computation, TP constructs an efficient, low-communication computational closed loop. Specifically, referring to the diagram below, in the FFN layer, matrix A is column-partitioned to obtain $\rightarrow [A_{1} | A_{2}]$, and then each is processed by GeLU to obtain two partitions $\rightarrow [Y_{1} | Y_{2}]$, without any aggregation. Then, matrix B is row-partitioned to obtain $\begin{bmatrix} B_{1} \\ B_{2} \end{bmatrix}$, and the Y matrix and B matrix are directly multiplied: $\rightarrow [Y_{1} | Y_{2}] \times \begin{bmatrix} B_{1} \\ B_{2} \end{bmatrix} = \rightarrow [Y_{1}B_{1} | Y_{2}B_{2}]$. Up to this step, no aggregation has been performed.

Next, before dropout, $\rightarrow Y_{1}B_{1} | Y_{2}B_{2}$ needs to undergo an `All-Reduce` to obtain the complete tensor for dropout. After dropout, the final result $Z$ is obtained. The entire process involves only one aggregation, resulting in a mathematically strictly consistent final result. Subsequent layers can then follow the same procedure.

<div style="text-align: center;">
  <img src="./pics/cross-shard.png" alt="Cross Shard Diagram" style="width:50%;">
</div>

By alternating between columns -> rows -> columns -> ..., the output of the previous layer (whether fragmented or complete) is exactly the input format expected by the next layer. This design cleverly transforms the need for inter-layer communication from multiple expensive `All-Gather` operations (for restoring complete activation values) into a single, more efficient `All-Reduce` operation (for aggregating partial results).

Conversely, if only column partitioning is used, the output of each column needs to be all-gathered to obtain the complete tensor before subsequent calculations can be performed.

**Question 5:** Overall, what are the advantages and disadvantages of TP, FSDP1, and FSDP2?

These three represent different stages and orientations of technology, and their advantages and disadvantages are very distinct.

| Comparison Dimensions | TP | FSDP1 | FSDP2 |
| :--- | :--- | :--- | :--- |
| **Core Idea** | Partitioning for **Computation** | Partitioning for **Storage** | Partitioning for **Storage** (Refined) |
| **Code Intrusion** | **High**, requires rewriting the model layer | **Medium**, wrapper, but `FlatParameter` has side effects | **Very Low**, pure wrapper, transparent to the model code |
| **Segmentation Granularity** | Operator Level (Row/Column) | Module Level (Entire Module Compressed into One Block) | Parameter Level (Parameter-by-Parameter) |
| **Communication Content** | Activations | Complete `FlatParameter` | Single `Parameter` |
| **Communication Efficiency** | High efficiency, primarily `All-Reduce` | **Low efficiency**, communication redundancy | **Medium efficiency**, on-demand communication, easy to overlap |
| **Memory Pressure** | **Lowest** (Weight and activation values ​​are both fragmented) | **Highest** (The aggregation overhead of `FlatParameter` is very high) | **Medium** (Requires aggregation of a single parameter) |
| **Combinability** | **Poor**, complex internal logic | **Poor**, the `FlatParameter` mechanism is not easily combinable | **Extremely Strong**, can be seamlessly nested with TP/PP, etc.
| **Applicable Scenarios** | Giant layers that a single GPU cannot handle | **(Deprecated)** General model memory optimization | **(Mainstream)** General model memory optimization, large-scale cluster expansion |


The best choice among the three is not to choose one, but to integrate them by using TP and FSDP2 in combination: within a node (Intra-Node), use TP for the largest layers of the model; across the entire cluster (Inter-Node), wrap the TP-modified model with FSDP2 to achieve efficient data parallel scaling.

Having discussed so much, let's see how Megatron implements two TP blocks:

This code segments the MLP along the columns, stores a weight of 1/N for each rank, and then performs calculations.

<details>
<summary>
TP implementation of MLP
</summary>


Python
class ColumnParallelLinear(torch.nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        *,
        ...

    ):
        super(ColumnParallelLinear, self).__init__()
        world_size = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        self.output_size_per_partition = divide(output_size, world_size)

        # 1. Parameter partitioning
        Originally, the weights were [input_size, output_size], but now each GPU only stores [input_size, output_size/N].
        self.weight = Parameter(
                    torch.empty(
                        self.output_size_per_partition, # Output feature partitioning to reduce parameters per GPU
                        self.input_size,
                        device=torch.cuda.current_device(),
                        dtype=config.params_dtype,
                    )
                )

        
    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
    ):
        # Step 1: Copy input to all GPUs
        input_parallel = copy_to_tensor_model_parallel_region(input_)
        # Step 2: Each GPU independently calculates some results
        output_parallel = self._forward_impl(
            input=input_parallel,
            weight = weight,
            bias = bias,
            ...
            ),
        )
        # Step 3: Decide whether to aggregate the results as needed
        if gather_output:
            assert not self.sequence_parallel
            output = gather_from_tensor_model_parallel_region(output_parallel)
        else:
            output = output_parallel
```
</details>

The following section describes the TP partitioning of MHA: for the three parameter matrices Q, K, and V, partitioning is performed by columns, while for the linear layer B, partitioning is performed by rows.

<details>
<summary>
TP Implementation of Attention Head
</summary>

Python
class ParallelAttention(MegatronModule):
...

    def forward(self, hidden_states, attention_mask,
                encoder_output=None, inference_params=None,
                rotary_pos_emb=None):

        # hidden_states: Input tensor with shape [sq, b, h]
        # sq: sequence length
        # b: Batch size
        # h: Hidden layer dimension (hidden_size)

        ...

        if self.attention_type == AttnType.self_attn:
          
            # Step 1: Column-parallel computation of the QKV weight matrix
            # self.query_key_value is a ColumnParallelLinear layer.
            # Its weight matrix has been split by column (output dimension) during loading.
            # The original QKV weights are merged into a shape of [h, 3 * h], and after splitting, the weights on each GPU are [h, (3 * h) / N], where N is the TP world size.
            Therefore, the result of the forward computation, mixed_x_layer, is also segmented on the last dimension.
            # Shape of mixed_x_layer: [sq, b, (3 * h) / N]
            mixed_x_layer, _ = self.query_key_value(hidden_states)

            # Step 2: Reshape the tensor to separate the attention head
            # The goal of this step is to reshape the flat, segmented hidden dimensions (3 * h) / N into a structured shape that distinguishes the individual attention heads.
            # This is the most critical and complex step in the TP implementation.

            # self.num_query_groups_per_partition: The number of query groups allocated per GPU.
            # In standard MHA, each Q head is an independent group, so this value = num_attention_heads / world_size.
            # In GQA, multiple Q headers share a set of K/V headers. This value = num_query_groups_per_partition / world_size.
            
            # self.num_attention_heads_per_partition: The number of Q heads allocated per GPU. (num_attention_heads / world_size)
            # self.hidden_size_per_attention_head: The dimension of each attention head (h / num_attention_heads).
            
            Let's parse the last dimension of new_tensor_shape:
            # (self.num_attention_heads_per_partition // self.num_query_groups_per_partition + 2)
            # num_attention_heads_per_partition // num_query_groups_per_partition: The number of Q heads contained in each query group.
            # + 2: This means that each query group also includes a K header and a V header.
 
            # The entire expression calculates the total dimension of all Q, K, and V headers within a query group.
            new_tensor_shape = mixed_x_layer.size()[:-1] + (
                self.num_query_groups_per_partition,
                (
                    (self.num_attention_heads_per_partition // self.num_query_groups_per_partition + 2)
                    * self.hidden_size_per_attention_head
                ),
            )
            
            # Reshape [sq, b, (3 * h) / world_size] into [sq, b, num_groups_per_gpu, group_dim]
            # group_dim represents the total dimension of all Q, K, V headers within a query group.
            mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)

            # Step 3: Extract Q, K, V from the reshaped tensor
            # At this point, we separate Q, K, and V along the last dimension (dim=3), i.e., group_dim.
            # This split is performed independently on each GPU, and it operates on data that has already been split by TP.
            (query_layer, key_layer, value_layer) = torch.split(
                mixed_x_layer,
                [
                    # Total dimensions of Q: (Number of Q heads in each group * Dimension of a single head)
                    (
                        self.num_attention_heads_per_partition // self.num_query_groups_per_partition
                        * self.hidden_size_per_attention_head
                    ),
                    # Total dimension of K: (1 K heads * dimension of a single head)
                    self.hidden_size_per_attention_head,
                    # Total dimensions of V: ​​(1 V head * dimension of a single head)
                    self.hidden_size_per_attention_head
                ],
                dim=3)
            
            # After splitting, the resulting query_layer, key_layer, and value_layer are only a part of the global Q, K, and V (slices).
            # query_layer shape: [sq, b, num_groups_per_gpu, num_q_heads_in_group * head_dim]
            # key_layer shape: [sq, b, num_groups_per_gpu, head_dim]
            # value_layer shape: [sq, b, num_groups_per_gpu, head_dim]

            # Step 4: Arrange the shape of Q for attention calculation
            # Recombine the last two dimensions of query_layer, merging "group" and "head within group" into a total "attention head" dimension.
            # The final result is a shape that facilitates subsequent attention score calculation.
            # Final shape: [sq, b, num_q_heads_on_this_gpu, head_dim]
            query_layer = query_layer.view(query_layer.size(0),
                                           query_layer.size(1), -1, self.hidden_size_per_attention_head)

            # At this point, key_layer and value_layer also need to undergo similar reshape and preparation (not fully shown in the code).
            # Next, each GPU will independently calculate the attention score for the portion of the head it is responsible for, using its own Q, K, V slices.
            # Finally, in the output linear layer of the Attention module (a RowParallelLinear layer), all GPU results are aggregated through All-Reduce to obtain the final complete output.
```

</details>

### PP

Pipeline parallelism aligns with the concept of pipeline parallelism learned in undergraduate computer organization courses, splitting multiple layers of a model along a rank. A batch of data is divided into smaller micro-batches, which are then executed pipelinedly across different ranks. PPs (Programmers) involve relatively little data communication, communicating only between adjacent pipeline segments within a PP group, while TPs (Transaction Processors) communicate across the entire TP group. A common strategy is to distribute PP groups across different nodes, prioritizing TPs on the same node. Pipeline parallelism is a serialized computation process with peer-to-peer (P2P) communication. While the amount of data communicated per token is relatively small, it is frequent, and due to the characteristics of pipelines, pipeline bubbles can form.

**Parallelism in conventional pipelines**

In a typical forward-then-backward pipeline, the model is broken down into multiple stages, with each GPU responsible for a portion of the layers. The data is then divided into several micro-batches, each of which sequentially passes through a different stage. For example:


<div style="text-align: center;">
  <img src="./pics/fthenb.png" alt="Forward Then Backward Diagram" style="width:50%;">
</div>

Forward and backward propagation are executed sequentially, meaning backward propagation only begins after forward propagation is complete. This leads to low resource utilization among GPUs; moreover, because forward and backward propagation are executed sequentially, intermediate variables required for backward propagation cannot be released, resulting in excessive memory usage, or even OutOfMemoryError (OOM).

**1F1B**

To address the FThenB problem, the 1F1B scheduling strategy was introduced. 1F1B stands for 1 Forward 1 Backward, meaning it propagates forward on one side and backward on the other.

<div style="text-align: center;">
  <img src="./pics/1f1b.png" alt="1F1B Diagram" style="width:50%;">
</div>

In 1F1B, forward and backward propagation alternate, so the forward propagation result can be released immediately while calculating the backward propagation of a micro-batch. This alternating execution mode reduces memory usage and the bubble.

**Interleaved Pipelining**

While conventional pipelined parallelism improves the efficiency of parallel computing to some extent, problems persist as model parameters continue to increase: some GPUs may become idle while waiting for other stages to complete. To further optimize this, Megatron-LM proposes interleaved pipelined parallelism, which introduces finer-grained model partitioning on top of conventional pipelines.

The model is further divided into multiple chunks (num_model_chunks), each with its own micro-batch and chunks executed alternately, allowing each GPU to handle computations from different layers simultaneously.

<div style="text-align: center;">
  <img src="./pics/chunked_pp.png" alt="Chunked PP Diagram" style="width:50%;">
</div>

### SP

I still recommend reading this article: [https://zhuanlan.zhihu.com/p/4083427292](https://zhuanlan.zhihu.com/p/4083427292).

Sequence parallelism is an important optimization technique in Megatron-LM, aiming to further reduce the memory usage when training long sequence models, especially the memory used for activation values. It works in conjunction with TP (Transmission Parallelism) and is usually deployed within a TP Group. The core idea of ​​SP (Sequence Parallelism) is to borrow the way TP distributes model weights across multiple GPUs and also distributes activation values ​​across different GPUs.

Let's first look at the case where only TP is available:

<div style="text-align: center;">
  <img src="./pics/tp.png" alt="TP Diagram" style="width:80%;">
</div>

Compared to TP, TP + SP retains the original TP parallel module, only adding SP (sequence parallel processing) to the input/output parts of Attn and MLP.

<div style="text-align: center;">
  <img src="./pics/tp+sp.png" alt="TP + SP Diagram" style="width:80%;">
</div>

For the portion that already has a tensor (TP), the activation values ​​are inherently stored separately. Therefore, SP (Synchronous Parallelism) optimizes the LayerNorm and Dropout parts of the graph. These operations are independent in terms of sequence dimension. For example, Layer Normalization normallys the embedding of each token independently, and Dropout applies dropout to each element independently. For these operations, we do not need to have the complete sequence data on each GPU. Sequence parallelism leverages this by splitting the sequence length of the input tensor across the GPUs within the tensor parallelism group.

Specifically, assume the size of the TP group is `tp_size`. A typical input tensor to a Transformer layer might have the shape `(sequence_length, batch_size, hidden_size)`. During sequence parallelism, the `sequence_length` dimension of this tensor is split into `tp_size` parts. Each TP rank processes only a portion of the sequence, i.e., `(sequence_length / tp_size, batch_size, hidden_size)`.

However, attention is sequence-dependent. When computing the Query, Key, and Value matrix multiplication, each Query needs to interact with all the Keys in the sequence. Therefore, before computing attention, the segmented sequence fragments from each GPU must be all-gathered to reconstruct the complete sequence. After the self-attention computation is complete, if subsequent operations can be sequence-parallelized, the output of the attention mechanism needs to be segmented again.

In forward propagation, this is typically a simple slice operation, where each GPU takes its own portion of the sequence. In backpropagation, the corresponding operation is usually Reduce-Scatter. Gradient calculation is first performed on the complete sequence, and then the Reduce-Scatter operation distributes and accumulates the gradients to the corresponding sequence segments on each GPU.

### CP

https://zhuanlan.zhihu.com/p/5502876106

Megatron also supports context parallelism. CP and SP are very similar: SP only segments Layernorm and Dropout along the sequence dimension, while CP segments all inputs along the sequence dimension, which can be seen as an enhanced version of SP, performing local optimizations on the original. Enabling CP will override the effects of SP. Except for the Attention module, Layernorm and Dropout are handled the same way in CP as in SP.

During the Attention calculation process, the Q of each token is calculated together with the K and V of other tokens in the same sequence. Therefore, after starting CP, before calculating Attention, the K and V of all tokens need to be obtained through all-gather, and the gradients need to be distributed through reduce_scatter during the reverse calculation.

To reduce memory usage, each GPU only needs to store a portion of the key-value blocks during forward propagation, and obtains all key-value data through all-gather communication during reverse propagation.

CP (Context Parallel Size) can better solve the OOM (Out of Memory) problem in long-context training. Each GPU only needs to process a portion of the sequence, reducing communication and computation by a factor of CP while keeping TP (Transactions Per Second) unchanged. Activation also decreases by a factor of CP. The performance of CP optimization is shown in the figure below. In Megatron, it is used by specifying `--context-parallel-size`, and the final `world_size = CP * PP * DP * TP`.

<div style="text-align: center;">
  <img src="./pics/tp+cp.png" alt="TP + CP Diagram" style="width:80%;">
</div>


### EP

In terms of parallelization, Megatron-Core also supports expert parallelism.

The logic of Expert Parallelism is shown in the diagram below. Each EP rank contains only a subset of experts. Tokens on an EP rank often need to be distributed to other EP rank based on the gating results, thus requiring all-to-all communication.

<div style="text-align: center;">
  <img src="./pics/ep.png" alt="ep" style="width:80%;">
</div>

Taking 4 experts, 2 EP ranks, and top-k=2 as an example, each EP rank in the following figure has 3 tokens:

<div style="text-align: center;">
  <img src="./pics/epall2all.png" alt="epall2all" style="width:80%;">
</div>


The token allocation for EP rank 0 is as follows:
Token 1 → Expert 1 and Expert 2
Token 2 → Expert 1 and Expert 2
Token 3 → Expert 0 and Expert 3
Before all-to-all communication, local tokens need to be permute/grouped according to the gating results, grouping tokens destined for the same expert. These tokens are then sent to the corresponding expert rank via all-to-all communication.

After the calculations are completed on local experts, the original ep rank needs to be sent. This is the reverse of an all-to-all process, corresponding to the all-to-all combine in the diagram above. The communication volume is the same as that of all-to-all dispatch.


### Combination

Combining multiple parallel techniques leads to complex interactions. The constant focus remains on how to combine these techniques to maximize the training throughput of large models within a given batch size while ensuring training correctness.

Megatron-LM proposed PTD-P, which utilizes a combination of pipelined parallelism across multi-GPU servers, tensor parallelism within multi-GPU servers, and data parallelism to train models with trillions of parameters in an optimized cluster environment with high-bandwidth links between GPUs on the same server and across servers, and is easily scalable.

![image](https://hackmd.io/_uploads/HJqFPNUBgg.png)

### Summary of Communication Methods

- TP: All-reduce is used once in forward propagation and then all-reduce is used again in reverse propagation;
- PP: Activation and gradients are passed between the pre- and post-stages via Send/Recv; communication is low, and it is usually deployed across nodes (Infiniband).
- DDP: After each layer is reversed, the gradient is synchronized through all-reduce; suitable for horizontal scaling to increase throughput.
- FSDP: Use all-gather aggregation parameters for both forward and backward passes, then reduce-scatter aggregation of gradients.
- SP: All-gather + reduce-scatter is used once in both forward and reverse directions, resulting in the same communication throughput as using TP alone.
- EP: The forward and reverse processes use all-to-all dispatch to distribute tokens to the corresponding expert's GPU based on the routing results, and all-to-all combine to collect the expert's computation results back to the original GPU.

【TODO CP】

When considering how to set up parallel groups, we use the order tp-cp-ep-dp-pp. We believe that the earlier the parallel group is, the greater the communication load, so we try to arrange them on a single machine. tp-cp-ep-dp-pp is the default order in the Megatron code. Of course, we can modify it according to the actual situation, but the communication load must be considered.


## Megatron Source Code Reading

[megatron code walk through](https://space.keter.top/docs/high_performance/Megatron%E6%BA%90%E7%A0%81%E9%98%85%E8%AF%BB/pretrain_process)

[Quickly summarize the TODO for this article]

## Use of Megatron in the RL Framework

1. slime

The [slime](https://github.com/THUDM/slime/blob/main/README_zh.md) uses Megatron as the sole training backend. According to zilin, FSDP should be added later to support academic use. Debugging Megatron is extremely painful.

2. AreaL

AreaL natively supports megatron backend, and members of the SGLang RL Group also currently support DeepSpeed-AutoTP on AreaL.

3. verl

Verl currently uses Megatron-Core.

[Check this section]

## Backend Selection

Given Megatron's unparalleled ease of use, deciding whether to use it is a crucial consideration. According to a respected senior colleague, if the training efficiency loss compared to Megatron is less than 20% when choosing DeepSpeed ​​or FSDP, the easier-to-use framework should be chosen without hesitation; the same logic applies to comparing FSDP and DeepSpeed.

In my opinion, Megatron should be chosen in the following situations: a small number of models, with only a few closed-source LLMs maintained long-term, allowing time to be invested in writing LayerSpecs and weight mappings; pursuit of extreme performance requiring the highest hardware utilization such as 3D parallelism (TP × PP × ZeRO-DP), Flash-Attn, and FP8; proximity to large-scale models and clustered GPUs; and maintenance by a professional AI infrastructure engineer. Conversely, other frameworks are preferable in scenarios such as: a large number of models or frequent structural modifications, making rewriting Megatron for adaptation too costly; smaller training scales, where PyTorch FSDP can be used to directly wrap the models; and limited cross-node bandwidth leading to the use of NVLink and reduced TP efficiency.

Is the communication between Zero and TP on the same order of magnitude? Or even higher for Zero?

ZeRO has higher communication volume, especially for models with a large number of parameters. Zero requires all-gather parameters and reduce-scatter gradients for each layer, while TP has relatively fixed communication volume, only performing all-reduce communication of computation results at specific operation points.


## Megatron Implementation in Verl

As mentioned earlier, the models and framework in Megatron are not decoupled, requiring manual model splitting and adaptation, resulting in terrible compatibility. Let's take a closer look at Verl's integration of Megatron:


1. Model Management: `registry.py` provides unified model registration and management;
2. Configuration Conversion: `config_converter.py` handles configuration conversion between different models;
3. Model creation: `model_initializer.py` is responsible for model initialization;
4. Forward propagation: `model_forward.py` defines the model's inference logic;
5. Weight processing: `weight_converter.py` and `saver.py` handle weight conversion and saving;
6. Model loading: `loader.py` is responsible for loading weights;
7. Tool support: `util.py` provides sequence processing tools;

To support a model in Megatron, the steps required are roughly as follows:

1. Construct the HuggingFace model using mcore's `GPTModel`: Convert the HuggingFace configuration to mcore's `TransformerConfig`; for example, convert the LLaMA/Qwen configuration (number of layers, dimensions, number of attention heads, etc.) into a field format acceptable to mcore. Initialize mcore's `GPTModel` with this `TransformerConfig`. Load the HuggingFace weights into the `GPTModel`, paying attention to weight format conversion and dimension reshaping.
2. Convert the mcore model weights to HuggingFace format for rollout; resolve the differences in weight structure/naming between mcore and HuggingFace, such as `transformer.layers.0.attn.query.weight` and `model.layers.0.q_proj.weight`. Perform online weight resharding for the rollout engine. Considering the complex parallelism of mcore, dynamic handling of slicing methods, communication strategies, loading order, etc., is required.

Let's take a closer look at the code. The process of building a megatron training model starts with `ActorRolloutRefWorker` in megatron_worker.py, specifically `ActorRolloutRefWorker.build_model_optimizer`:

1. Loading the config: First, `build_model_optimizer` calls `MegatronWorker._init_hf_config_and_tf_config` in `verl/single_controller/base/megatron/worker.py`: it first reads the hf config from the pre-trained model, then calls `registry.hf_to_mcore_config`, which converts the hf model config into the config format required by Megatron (`megatron.core.transformer.TransformerConfig`, i.e., `tfconfig`) according to the corresponding conversion function in the registry. This part obtains both the `hfconfig` and the converted `tfconfig`.
2. Loading the model: `get_model` is the scheduler for the main process of building the model in distributed training. It calls `model_provider_func` multiple times to construct each sub-module based on the current parallel position of the process.
It is responsible for returning the actual sub-model structure that the current rank should hold, based on the `pre_process` and `post_process` positions, model type, MoE/VLM and other characteristics.
3. Loading Weights: After model initialization, `load_mcore_dist_weights` (https://github.com/volcengine/verl/blob/281ecd4cc167afe676dcbaf1612009b5b81555c1/verl/utils/model.py#L536) loads the Megatron distributed weights using `megatron.core.dist_checkpointing`. If using HuggingFace weights, they can also be loaded via `load_megatron_gptmodel_weights`, which further calls `_load_hf_model` to load HF weights.

【TODO】

