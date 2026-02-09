#include <sycl/sycl.hpp>
#include <vector>
#include <iostream>
#include <random>
#include <fstream>
#include <limits>
#include <chrono>
#include <algorithm>


//TODO: Organize this so all functions above main are within a class 

const int INF = std::numeric_limits<int>::max();

struct Graph {
    int* offsets;
    int* neighbors;
    int* distances;
    int* parent;
};

struct Edge {
    int u, v, weight;
};

// DSU Find with Path Compression
int find_set(int i, int* sets) {
    while (i != sets[i]) {
        sets[i] = sets[sets[i]]; 
        i = sets[i];
    }
    return i;
}

void printProgressBar(int current_level, int max_estimated) {
    float progress = (float)current_level / max_estimated;
    if (progress > 1.0f) progress = 1.0f;
    int width = 50;
    int pos = width * progress;
    std::cout << "\rExploring Maze: [";
    for (int i = 0; i < width; ++i) {
        if (i < pos) std::cout << "=";
        else if (i == pos) std::cout << ">";
        else std::cout << " ";
    }
    std::cout << "] Level: " << current_level << std::flush;
}

void level_synchronous_bfs(sycl::queue& q, int start_node, Graph& g, int num_nodes, int width, int height) {
    q.fill(g.distances, INF, num_nodes);
    q.fill(g.parent, -1, num_nodes);
    q.memset(g.distances + start_node, 0, sizeof(int)).wait();

    bool changes = true;
    int current_level = 0;
    int max_estimated_levels = width + height; 
    bool* d_changed = sycl::malloc_device<bool>(1, q);

    while (changes) {
        changes = false;
        q.memset(d_changed, 0, sizeof(bool)).wait();

        q.submit([&](sycl::handler& h) {
            int* neighbors = g.neighbors;
            int* distances = g.distances;
            int* parent = g.parent;
            int* offsets = g.offsets;

            h.parallel_for(sycl::range<1>(num_nodes), [=](sycl::id<1> idx) {
                int u = (int)idx[0];
                if (distances[u] == current_level) {
                    for (int i = offsets[u]; i < offsets[u + 1]; ++i) {
                        int v = neighbors[i];
                        auto dist_ref = sycl::atomic_ref<int, sycl::memory_order::relaxed, 
                                                            sycl::memory_scope::device, 
                                                            sycl::access::address_space::global_space>(distances[v]);
                        int expected = INF; 
                        if (dist_ref.compare_exchange_strong(expected, current_level + 1)) {
                            parent[v] = u;
                            *d_changed = true;
                        }
                    }
                }
            });
        }).wait();

        q.memcpy(&changes, d_changed, sizeof(bool)).wait();
        current_level++;

        if (current_level % 100 == 0) {
            printProgressBar(current_level, max_estimated_levels);
        }
    }
    std::cout << "\nExploration Complete." << std::endl;
    sycl::free(d_changed, q);
}

int main() {
    sycl::queue q{sycl::default_selector_v};
    std::cout << "Running on: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

    const int width = 10000; 
    const int height = 10000;
    const int num_nodes = width * height;
    const int max_mst_edges = num_nodes - 1;
    
    std::cout << "Generating edge weights..." << std::endl;
    std::vector<Edge> host_edges;
    host_edges.reserve((width - 1) * height + (height - 1) * width);
    
    std::mt19937 rng(42); // Fixed seed for debugging, or use chrono for randomness
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int u = y * width + x;
            if (x < width - 1) host_edges.push_back({u, u + 1, (int)rng()});
            if (y < height - 1) host_edges.push_back({u, u + width, (int)rng()});
        }
    }

    std::sort(host_edges.begin(), host_edges.end(), [](const Edge& a, const Edge& b) {
        return a.weight < b.weight;
    });

    int* d_sets = sycl::malloc_device<int>(num_nodes, q);
    Edge* d_all_edges = sycl::malloc_device<Edge>(host_edges.size(), q);
    int* d_mst_count = sycl::malloc_device<int>(1, q);
    // Allocate exactly enough for an MST
    int* d_edges_u = sycl::malloc_device<int>(num_nodes, q); 
    int* d_edges_v = sycl::malloc_device<int>(num_nodes, q);

    q.memcpy(d_all_edges, host_edges.data(), sizeof(Edge) * host_edges.size());
    q.parallel_for(sycl::range<1>(num_nodes), [=](sycl::id<1> idx) {
        d_sets[idx] = (int)idx[0];
    });
    q.fill(d_mst_count, 0, 1).wait();

    std::cout << "Filtering Edges..." << std::endl;
    q.submit([&](sycl::handler& h) {
        size_t total_e = host_edges.size();
        h.parallel_for(sycl::range<1>(total_e), [=](sycl::id<1> idx) {
            int u = d_all_edges[idx].u;
            int v = d_all_edges[idx].v;
            
            int root_u = find_set(u, d_sets);
            int root_v = find_set(v, d_sets);

            if (root_u != root_v) {
                auto atomic_root = sycl::atomic_ref<int, sycl::memory_order::relaxed, 
                                   sycl::memory_scope::device>(d_sets[root_u]);
                
                if (atomic_root.compare_exchange_strong(root_u, root_v)) {
                    auto count_ref = sycl::atomic_ref<int, sycl::memory_order::relaxed, 
                                     sycl::memory_scope::device>(*d_mst_count);
                    int e_idx = count_ref.fetch_add(1);
                    // Guard against race-induced overflows
                    if (e_idx < num_nodes) {
                        d_edges_u[e_idx] = u;
                        d_edges_v[e_idx] = v;
                    }
                }
            }
        });
    }).wait();

    int final_edge_count;
    q.memcpy(&final_edge_count, d_mst_count, sizeof(int)).wait();
    if (final_edge_count > max_mst_edges) final_edge_count = max_mst_edges;
    
    std::cout << "Flattening " << final_edge_count << " edges..." << std::endl;
    
    std::vector<int> h_u(final_edge_count), h_v(final_edge_count);
    q.memcpy(h_u.data(), d_edges_u, sizeof(int) * final_edge_count);
    q.memcpy(h_v.data(), d_edges_v, sizeof(int) * final_edge_count).wait();

    std::vector<int> h_offsets(num_nodes + 1, 0);
    for(int i=0; i < final_edge_count; ++i) {
        h_offsets[h_u[i]]++;
        h_offsets[h_v[i]]++;
    }

    int total_neighbors = 0;
    for(int i=0; i<num_nodes; ++i) {
        int deg = h_offsets[i];
        h_offsets[i] = total_neighbors;
        total_neighbors += deg;
    }
    h_offsets[num_nodes] = total_neighbors;

    int* h_neighbors = sycl::malloc_shared<int>(total_neighbors, q);
    std::vector<int> current_pos = h_offsets;
    for(int i=0; i < final_edge_count; ++i) {
        h_neighbors[current_pos[h_u[i]]++] = h_v[i];
        h_neighbors[current_pos[h_v[i]]++] = h_u[i];
    }

    int* d_distances = sycl::malloc_device<int>(num_nodes, q);
    int* d_parent = sycl::malloc_device<int>(num_nodes, q);
    int* d_offsets = sycl::malloc_device<int>(num_nodes + 1, q);
    q.memcpy(d_offsets, h_offsets.data(), sizeof(int)*(num_nodes+1)).wait();

    Graph g = { d_offsets, h_neighbors, d_distances, d_parent };
    
    auto start_time = std::chrono::high_resolution_clock::now();
    level_synchronous_bfs(q, 0, g, num_nodes, width, height);
    auto end_time = std::chrono::high_resolution_clock::now();
    std::cout << "Pathfinding: " << std::chrono::duration<double, std::milli>(end_time - start_time).count() << " ms" << std::endl;

    std::vector<int> res_parent(num_nodes);
    std::vector<int> res_dist(num_nodes);
    q.memcpy(res_parent.data(), d_parent, sizeof(int)*num_nodes);
    q.memcpy(res_dist.data(), d_distances, sizeof(int)*num_nodes).wait();

    std::vector<bool> path_mask(num_nodes, false);
    int curr = num_nodes - 1;
    if (res_dist[curr] != INF) {
        while (curr != -1) {
            path_mask[curr] = true;
            curr = res_parent[curr];
        }
    }

    std::cout << "Writing maze.ppm..." << std::endl;
    std::ofstream ppm("maze.ppm", std::ios::binary);
    int img_w = width * 2 + 1, img_h = height * 2 + 1;
    ppm << "P3\n" << img_w << " " << img_h << "\n255\n";
    
    for(int y = 0; y < img_h; ++y) {
        for(int x = 0; x < img_w; ++x) {
            if (y % 2 == 0 || x % 2 == 0) {
                bool is_path_edge = false;
                if (y % 2 != x % 2) { 
                    int r1 = (y-1)/2, c1 = (x-1)/2, r2 = y/2, c2 = x/2;
                    if (r1 >= 0 && c1 >= 0 && r2 < height && c2 < width) {
                        int u = r1 * width + c1, v = r2 * width + c2;
                        for(int i = h_offsets[u]; i < h_offsets[u+1]; ++i) {
                            if(h_neighbors[i] == v) {
                                if(path_mask[u] && path_mask[v] && (res_parent[u]==v || res_parent[v]==u)) ppm << "255 0 0 "; 
                                else ppm << "255 255 255 "; 
                                is_path_edge = true; break;
                            }
                        }
                    }
                }
                if (!is_path_edge) ppm << "0 0 0 "; 
            } else {
                int u = (y/2) * width + (x/2);
                if (path_mask[u]) ppm << "255 0 0 ";
                else ppm << "255 255 255 ";
            }
        }
        ppm << "\n";
    }

    sycl::free(d_sets, q);
    sycl::free(d_all_edges, q);
    sycl::free(d_mst_count, q);
    sycl::free(d_edges_u, q);
    sycl::free(d_edges_v, q);
    sycl::free(d_offsets, q);
    sycl::free(h_neighbors, q);
    sycl::free(d_distances, q);
    sycl::free(d_parent, q);

    return 0;
}
