import jax
import jax.numpy as jnp

import optax
from flax import linen as nn

import jraph
from gnn_jax.meshgraphnet import save_checkpoint, close_checkpointer, load_checkpoint
from gnn_jax.data.cylinderflow_dm.load import threaded_trajectory_iterator, NodeType
from gnn_jax.data.cylinderflow_dm.trajectory import Trajectory

from pathlib import Path
import time
import csv
import json

# -------------------------
# Utilities
# -------------------------

def next_pow2(n: int):
    if n <= 1:
        return 1
    return 1 << (n-1).bit_length()

def create_variables(rng, model, max_tstep):
    # dummy init (only feature dims matter)
    N = 4
    E = 6
    node_dim = model.node_feat_dim
    node_in = jnp.zeros((N, node_dim), dtype=jnp.float32)
    edge_in = jnp.zeros((E, model.edge_feat_dim), dtype=jnp.float32)
    senders = jnp.zeros((E,), dtype=jnp.int32)
    receivers = jnp.zeros((E,), dtype=jnp.int32)

    if max_tstep is None:
        return model.init(rng, node_in, edge_in, senders, receivers)
    else:
        return model.init(rng, 0.42, node_in, edge_in, senders, receivers)

def train(model, cfg_train, train_path, meta_path, max_tstep=None, train_traj_ids=None, resume=False, dt_step=1, pushforward_trick=False):
    seed = int(cfg_train.get("seed", 0))
    lr = float(cfg_train.get("learning_rate", 1e-4))
    steps = int(cfg_train.get("steps", 500))
    steps_per_log = int(cfg_train.get("steps_per_log", 100))
    log_path = Path(cfg_train["log"])
    ckpt_dir = Path(cfg_train["ckpt_dir"])

    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    variables = create_variables(init_rng, model, max_tstep)
    params = variables["params"]
    stats = variables["stats"]
    tx = optax.adam(
            optax.exponential_decay(
                init_value=lr,
                transition_steps=steps // 10,
                decay_rate=0.9,
                staircase=True
                )
            )
    opt_state = tx.init(params)

    with open(meta_path, "r") as f:
        meta = json.load(f)
    dt_min = meta["dt"]

    if max_tstep is None and not pushforward_trick:
        @jax.jit
        def train_step(params, stats, opt_state,
                       node_in, edge_in, senders, receivers, target_delta_v, node_mask, edge_mask):

            def loss_fn(params):
                vars_ = {"params": params, "stats": stats}
                target_norm = model.apply(
                        vars_,
                        target_delta_v,
                        method=lambda m,x: m.out_data_norm.normalize(x)
                        )
                pred = model.apply(
                    vars_, node_in, edge_in, senders, receivers, edge_mask
                )
                err = pred - target_norm
                mse = jnp.sum((err ** 2) * node_mask[:, None]) / (jnp.sum(node_mask) + 1e-8)
                return mse

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            return params, opt_state, loss
    elif max_tstep is None and pushforward_trick:
        @jax.jit
        def train_step(params, stats, opt_state,
                       node_in, edge_in, senders, receivers, target_delta_v, target_delta_v2,
                       node_mask, edge_mask):

            def loss_fn(params):
                vars_ = {"params": params, "stats": stats}
                target_norm = model.apply(
                        vars_,
                        target_delta_v,
                        method=lambda m,x: m.out_data_norm.normalize(x)
                        )
                pred = model.apply(
                    vars_, node_in, edge_in, senders, receivers, edge_mask
                )
                err = pred - target_norm
                mse = jnp.sum((err ** 2) * node_mask[:, None]) / (jnp.sum(node_mask) + 1e-8)

                delta_v = model.apply(
                        vars_,
                        pred,
                        method=lambda m,x: m.out_data_norm.denormalize(x)
                        )
                v_t2_pred = node_in[:, :model.node_out_dim] + delta_v
                node_in2 = jnp.concatenate(
                    [
                        jax.lax.stop_gradient(v_t2_pred),
                        node_in[:, model.node_out_dim:]
                    ],
                    axis=-1
                )
                target_norm2 = model.apply(
                        vars_,
                        target_delta_v2,
                        method=lambda m,x: m.out_data_norm.normalize(x)
                        )
                pred2 = model.apply(
                    vars_, node_in2, edge_in, senders, receivers, edge_mask
                )
                err2 = pred2 - target_norm2
                mse2 = jnp.sum((err2 ** 2) * node_mask[:, None]) / (jnp.sum(node_mask) + 1e-8)

                return mse + mse2

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            return params, opt_state, loss
    elif pushforward_trick:
        @jax.jit
        def train_step(params, stats, opt_state,
                       dt_in, node_in, edge_in, senders, receivers, target_delta_v, target_delta_v2,
                       node_mask, edge_mask):

            def loss_fn(params):
                vars_ = {"params": params, "stats": stats}
                target_norm = model.apply(
                        vars_,
                        target_delta_v,
                        method=lambda m,x: m.out_data_norm.normalize(x)
                        )
                pred = model.apply(
                    vars_, dt_in, node_in, edge_in, senders, receivers, edge_mask
                )
                err = pred - target_norm
                mse = jnp.sum((err ** 2) * node_mask[:, None]) / (jnp.sum(node_mask) + 1e-8)

                delta_v = model.apply(
                        vars_,
                        pred,
                        method=lambda m,x: m.out_data_norm.denormalize(x)
                        )
                v_t2_pred = node_in[:, :model.node_out_dim] + delta_v
                node_in2 = jnp.concatenate(
                    [
                        jax.lax.stop_gradient(v_t2_pred),
                        node_in[:, model.node_out_dim:]
                    ],
                    axis=-1
                )
                target_norm2 = model.apply(
                        vars_,
                        target_delta_v2,
                        method=lambda m,x: m.out_data_norm.normalize(x)
                        )
                pred2 = model.apply(
                    vars_, dt_in, node_in2, edge_in, senders, receivers, edge_mask
                )
                err2 = pred2 - target_norm2
                mse2 = jnp.sum((err2 ** 2) * node_mask[:, None]) / (jnp.sum(node_mask) + 1e-8)

                return mse + mse2

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            return params, opt_state, loss
    else:
        print("Making train step with dt")
        @jax.jit
        def train_step(params, stats, opt_state,
                       dt_in, node_in, edge_in, senders, receivers, target_delta_v, node_mask, edge_mask):

            def loss_fn(params):
                vars_ = {"params": params, "stats": stats}
                target_norm = model.apply(
                        vars_,
                        target_delta_v,
                        method=lambda m,x: m.out_data_norm.normalize(x)
                        )
                pred = model.apply(
                    vars_, dt_in, node_in, edge_in, senders, receivers, edge_mask
                )
                err = pred - target_norm
                mse = jnp.sum((err ** 2) * node_mask[:, None]) / (jnp.sum(node_mask) + 1e-8)
                return mse

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            return params, opt_state, loss

    @jax.jit
    def accumulate_stats(stats, node_in, edge_in, target_delta_v):
        vars_ = {"params": {}, "stats": stats}
        _, mutated = model.apply(
            vars_,
            node_in, edge_in, target_delta_v,
            method=model.accumulate_norms,
            mutable=["stats"],
        )
        return mutated["stats"]

    init_traj_it = lambda: threaded_trajectory_iterator(train_path, meta_path, traj_ids=train_traj_ids)
    traj_it = init_traj_it()
    traj_id = -1

    if resume is False:
        total_num_nodes_seen = 0
        accumulate_stats_flag = True
        steps_per_traj = 1
        log_f = open(log_path, "w")
        log_writer = csv.writer(log_f)
        log_writer.writerow(["epoch", "traj_id", "step", "loss", "elapsed_time"])

        start_step = 0
        epoch = 0

    else:
        log_f = open(log_path, "a")
        log_writer = csv.writer(log_f)

        total_num_nodes_seen = 5_00_000
        accumulate_stats_flag = False
        steps_per_traj = 10

        fresh_opt_state = opt_state
        state = load_checkpoint(resume)
        start_step = state["step"] + 1
        params = state["params"]
        loaded_opt_state = state["opt_state"]
        opt_state = tuple(
                type(fresh)(**loaded)
                for fresh, loaded in zip(fresh_opt_state, loaded_opt_state)
                )
        print([type(tt) for tt in opt_state])
        stats = state["stats"]
        epoch = state["epoch"] + 1
        rng = state["rng"]

    last_log_time = time.perf_counter()
    for step in range(steps - start_step):
        if step % steps_per_traj == 0:
            try:
                traj = next(traj_it)
            except StopIteration:
                log_f.flush()
                label = save_checkpoint(step, params, opt_state, stats, epoch, rng, ckpt_dir)
                print(f"Saving state @ step {step} | {ckpt_dir} | {label}")
                epoch += 1
                if epoch == 1 and total_num_nodes_seen < 1_000_000:
                    steps_per_traj = max((1_000_000 - total_num_nodes_seen) // (traj_id + 1), 1)
                else:
                    # steps_per_traj = max((steps - step) // (traj_id + 1), 2)
                    steps_per_traj = 10 # Trying to reduce sampling bias?
                    accumulate_stats_flag = False
                traj_id = -1
                traj_it = init_traj_it()
                traj = next(traj_it)
            traj_id += 1

            # Load from traj dict to traj obj
            traj = Trajectory(traj, model.edge_feat_dim)
            N_pad = next_pow2(2*traj.N)
            E_pad = next_pow2(2*traj.E)
            graph = traj.get_graph()
            graph = jraph.pad_with_graphs(
                    graph,
                    n_node=N_pad,
                    n_edge=E_pad
                    )
            mask_padded = jnp.pad(
                    traj.mask,
                    (0, N_pad - traj.mask.shape[0]),
                    )
            edge_padding_mask = jraph.get_edge_padding_mask(graph) # shape: (E_pad,)

        # --- Train by sampling (t_curr -> t_next) from the trajectory ---
        rng, n_tstep, node_in, target_delta_v, target_delta_v2 = traj.get_random_data_in_out(rng, max_tstep, n_tstep=dt_step, pushforward_trick=pushforward_trick)

        if accumulate_stats_flag:
            stats = accumulate_stats(stats, node_in, traj.edge_in, target_delta_v)
            total_num_nodes_seen += traj.N

        node_in_padded = jnp.pad(
                node_in,
                ((0, N_pad - node_in.shape[0]), (0,0)),
                )
        target_delta_v_padded = jnp.pad(
                target_delta_v,
                ((0, N_pad - target_delta_v.shape[0]), (0,0)),
                )

        # train params
        if max_tstep is None and not pushforward_trick:
            params, opt_state, loss = train_step(
                params, stats, opt_state,
                node_in_padded,
                graph.edges,
                graph.senders,
                graph.receivers,
                target_delta_v_padded,
                mask_padded,
                edge_padding_mask
            )
        elif max_tstep is None and pushforward_trick:
            target_delta_v2_padded = jnp.pad(
                    target_delta_v2,
                    ((0, N_pad - target_delta_v.shape[0]), (0,0)),
                    )
            params, opt_state, loss = train_step(
                params, stats, opt_state,
                node_in_padded,
                graph.edges,
                graph.senders,
                graph.receivers,
                target_delta_v_padded,
                target_delta_v2_padded,
                mask_padded,
                edge_padding_mask
            )
        elif pushforward_trick:
            target_delta_v2_padded = jnp.pad(
                    target_delta_v2,
                    ((0, N_pad - target_delta_v.shape[0]), (0,0)),
                    )
            params, opt_state, loss = train_step(
                params, stats, opt_state,
                n_tstep * dt_min,
                node_in_padded,
                graph.edges,
                graph.senders,
                graph.receivers,
                target_delta_v_padded,
                target_delta_v2_padded,
                mask_padded,
                edge_padding_mask
            )
        else:
            params, opt_state, loss = train_step(
                params, stats, opt_state,
                n_tstep * dt_min,
                node_in_padded,
                graph.edges,
                graph.senders,
                graph.receivers,
                target_delta_v_padded,
                mask_padded,
                edge_padding_mask
            )

        if step % steps_per_log == 0:
            loss_val = jax.device_get(loss).item()

            now = time.perf_counter()
            elapsed_time = now - last_log_time
            last_log_time = now

            print(f"epoch {epoch:06d} | traj_id {traj_id:06d} | step {step:06d} | loss {loss_val:.6e} | elapsed_time {elapsed_time}")
            log_writer.writerow([epoch, traj_id, step, loss_val, elapsed_time])

    log_f.close()
    print(f"Logs saved at {str(log_path)}")

    label = save_checkpoint(step, params, opt_state, stats, epoch, rng, ckpt_dir, label="final")
    print(f"Final check point saved @ {ckpt_dir} | {label}")
    close_checkpointer()

