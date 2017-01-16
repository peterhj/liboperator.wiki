## Loss

The most straightforward calculation is the forward operator, which produces a batch vector of losses.

    y <- fwd(op)

The scalar batch loss is typically a weighted sum of the components of the vector loss, or an inner product.

    L <- y^T . w

## Jacobian-vector product

With a batch size of B and a parameter dimension of D, the Jacobian is conventionally a B x D dimensional matrix. A Jacobian-vector product evaluates the directional derivative of the forward operator, which we call the "R-forward" operator.

    J . p <- rfwd(op)

## Transpose Jacobian-vector product

The transpose Jacobian-vector product reduces the gradients along the batch dimension. Typically, the vector weights consist of ones so that gradients are just being summed, but there are situations where we want the product `J^T . diag(v) . J` (usually natural gradient or Gauss-Newton methods). The backward operator yields this product.

    J^T . (w * v) <- bwd(op)

## Hessian-vector product

Applying a directional derivative to the backward operator, we can recover a Hessian-vector product. In fact, there are multiple Hessian-vector products that are computed, i.e. one per batch element. We denote the 3-dimensional batch-Hessian by `H(3)`. Recovering the traditional Hessian-vector product requires contracting `H(3)` by both the direction `p` and the batch weights `v` along the respective dimensions.

    H(3) . p . (w * v) <- rbwd(op)

## Diagonal Hessian-vector product

Replacing first derivatives with second derivatives in the Jacobian creates a diagonal batch-Hessian. The diagonal Hessian-vector product is the reduction of the full batch-diagonal Hessian.

    diag(H(3))^T . (w * v) <- bwd2(op)