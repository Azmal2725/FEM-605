import numpy as np 
from scipy.linalg import eigh
import matplotlib.pyplot as plt 
from matplotlib.collections import PolyCollection


# Domain dimensions
w = 1.0 # m
h = 1.0 # m

# Given parameters
kappa_bar = 385 # watt m^-1K^-1
rho = 6e3 # kgm^-3
rho_c = 3.8151e6 # Nm^-2K^-1


# Number of nodes along x and y axes
nen_x = 21
nen_y = 21


# Chosen time step 
dt = 10.0

# Meshing Function
def create_mesh(
        w,
        h, 
        nen_x,
        nen_y,
        elem_type
        ):
    
    elem_size = w / (nen_x-1)
    nel = 0

    # Create nodal coordinates
    x = np.linspace(0, w, nen_x)
    y = np.linspace(0, h, nen_y)

    # Combine nodal coordinates and labels into nodes list 
    nodal_coords = [(float(round(a,6)),float(round(b,6))) 
                            for b in y for a in x]
    node_labels = np.arange(1, len(nodal_coords)+1)
    nodes = [[int(label), coords] for label, coords in zip(node_labels, nodal_coords)]

    # Create nodal subdomains to apply initial conditions
    subdomain_left = [node for node in nodes if node[1][0]<0.5]
    subdomain_right = [node for node in nodes if node[1][0]>=0.5] 

    # Create quadrilateral elements
    if elem_type.lower() == 'quadrilateral':
        nel = (nen_x-1) * (nen_y-1)
        lb_y = 0
        ub_y = elem_size
        connectivity = []
        for _ in range(1, nen_y):
            lb_x = 0
            ub_x = elem_size    
            for _ in range(1, nen_x):
                temp_con = []
                for node in nodes:
                    if node[1][0]>=round(lb_x, 6) and node[1][1]>=round(lb_y, 6) and node[1][0]<=round(ub_x, 6) and node[1][1]<=round(ub_y, 6):
                        temp_con.append(node[0])

                # Ensure the nodes maintain counter clockwise order 
                temp_con[2], temp_con[3] = temp_con[3], temp_con[2]
                connectivity.append(temp_con)
                temp_con = []
                lb_x += elem_size
                ub_x += elem_size
            lb_y += elem_size
            ub_y += elem_size

    elif elem_type.lower() == 'triangle':
        nel = 2 * (nen_x-1) * (nen_y-1)
        lb_y = 0
        ub_y = elem_size
        connectivity = []
        for j in range(1, 2*nen_y-1):
            lb_x = 0
            ub_x = elem_size    
            for _ in range(1, nen_x):
                temp_con = []
                for node_id, (nx, ny) in nodes:
                    if not j % 2 == 0:
                        if nx == round(lb_x, 6) and ny == round(lb_y, 6) or nx == round(ub_x, 6) and ny == round(lb_y, 6) or nx == round(ub_x, 6) and ny == round(ub_y, 6):
                            temp_con.append(node_id)
                    elif j % 2 == 0:
                        if nx == round(lb_x, 6) and ny == round(lb_y, 6) or nx == round(lb_x, 6) and ny == round(ub_y, 6) or nx == round(ub_x, 6) and ny == round(ub_y, 6):
                            temp_con.append(node_id)
                if j % 2 == 0:
                    # Ensure the nodes maintain counter clockwise order 
                    temp_con[1], temp_con[2] = temp_con[2], temp_con[1]
                connectivity.append(temp_con)
                temp_con = []
                lb_x += elem_size
                ub_x += elem_size
            if j % 2 == 0:
                lb_y += elem_size
                ub_y += elem_size

    element_labels = np.arange(1, len(connectivity)+1)
    elements = [[int(label), con] for label, con in zip(element_labels, connectivity)] 
    
    return nodes, elements, subdomain_left, subdomain_right, nel  


# Function to get shape functions and their dervatives
def shape_function(
        elem_type, 
        xi,
        eta
        ):

    # Shape functions are defined in counter clockwise order
    if elem_type.lower() == 'quadrilateral':
        
        N1 = (1-xi)*(1-eta)/4
        N2 = (1+xi)*(1-eta)/4
        N3 = (1+xi)*(1+eta)/4
        N4 = (1-xi)*(1+eta)/4
        N1_xi = -1*(1-eta)/4
        N1_eta = -1*(1-xi)/4
        N2_xi = (1-eta)/4
        N2_eta = -1*(1+xi)/4
        N3_xi = (1+eta)/4
        N3_eta = (1+xi)/4
        N4_xi = -1*(1+eta)/4
        N4_eta = (1-xi)/4

        basis_funcs = [N1, N2, N3, N4]
        derivatives = [[N1_xi, N1_eta],
                       [N2_xi, N2_eta],
                       [N3_xi, N3_eta],
                       [N4_xi, N4_eta]]
        
        return np.array(basis_funcs), np.array(derivatives) 

    # Shape functions are defined in counter clockwise order
    elif elem_type.lower() == 'triangle':
        N1 = 1 - xi - eta
        N2 = xi
        N3 = eta
        N1_xi = -1
        N1_eta = -1
        N2_xi = 1
        N2_eta = 0
        N3_xi = 0
        N3_eta = 1

        basis_funcs = [N1, N2, N3]
        derivatives = [[N1_xi, N1_eta],
                       [N2_xi, N2_eta],
                       [N3_xi, N3_eta]]
        
        return np.array(basis_funcs), np.array(derivatives)

# Function to get quadrature points and weight
def quadrature(
        elem_type
):
    if elem_type.lower() == 'quadrilateral':
        p = 1/np.sqrt(3)
        quadrature_list = [
            (-p, -p, 1),
            (p, -p, 1),
            (p, p, 1),
            (-p, p, 1)]
        return quadrature_list
    elif elem_type.lower() == 'triangle':   
        quadrature_list = [
            (1/6, 1/6, 1/6),
            (2/3, 1/6, 1/6),
            (1/6, 2/3, 1/6),
        ] 
        return quadrature_list
    
# Function to apply dirichlet BC
def dirichlet_Bc(
        nodes, 
        stiffness_mat, 
        F_vect, 
        d_vect, 
        dirichlet_list
        ):
    
    idx_list = []
    stiffness_mat_D = stiffness_mat
    bc_val = []

    # Loop through each node for which dirichlet bc is given
    for dir_bc in dirichlet_list:

        # Here node[1][0] is used because 
        # dirichlet bc is only applied with respect to x 
        for node in nodes:
            if round(node[1][0], 6) == round(dir_bc[0], 6):
                idx_list.append(node[0] - 1) 
                bc_val.append(dir_bc[1])
    
    # Delete the row for which Dirichlet BC is given 
    stiffness_mat_D = np.delete(stiffness_mat_D, idx_list, axis=0)
    F_vect_D = np.delete(F_vect, idx_list, axis=0)

    # Move dirichlet BC value to the right 
    for bc, i in zip(bc_val, idx_list):
        
        temp_stiffness_mat = stiffness_mat_D.copy()
        multipliers = temp_stiffness_mat[:, i]
       
        for j, multiplier in enumerate(multipliers):
            F_vect_D[j] += (-1) * multiplier * bc
        d_vect[i] = bc

    # Delete the column for which dirichlet BC is given
    stiffness_mat_D = np.delete(stiffness_mat_D, idx_list, axis=1)

    return stiffness_mat_D, F_vect_D, d_vect, idx_list


# Define main solver function
def solver(
        w,
        h,
        nen_x,
        nen_y,
        dirichlet_list,
        elem_type,
        alpha,
        dt,
        f=None,
        neumann_list=None       
        ):
    
    # Create mesh
    nodes, elements, subdomain_left, subdomain_right, nel = create_mesh(
                                                            w, 
                                                            h, 
                                                            nen_x, 
                                                            nen_y, 
                                                            elem_type
                                                            )
    # Pre allocate global stiffnes matrix, global forcing vector, global solution vector
    mass_mat = np.zeros((len(nodes), len(nodes)))
    stiffness_mat = np.zeros((len(nodes), len(nodes)))
    F_vect = np.zeros((len(nodes), 1))
    d_vect = np.zeros((len(nodes), 1))

    # Get quadrature points and weight
    quadrature_list = quadrature(elem_type)

    # Define kappa matrix
    kappa_ij = kappa_bar * np.eye(2)

    for element in elements:

        # Get the label and nodes for this element
        elem_label = element[0]
        elem_nodes = element[1]
        elem_coords = np.array([nodes[elem_node - 1][1] for elem_node in elem_nodes])

        # Pre allocate local mass and stiffness matrix and local forcing vector for each element
        elem_mass = np.zeros((len(elem_nodes), len(elem_nodes)))
        elem_stiff = np.zeros((len(elem_nodes), len(elem_nodes)))
        elemF_vect = np.zeros((len(elem_nodes), 1))

        # Loop through quadrature points
        for xi, eta, w_q in quadrature_list:
                N, N_deriv = shape_function(
                    elem_type, 
                    xi,
                    eta   
                )

                # Calculate Jacobian, Jacoiban inverse and determinant for the element
                J = N_deriv.T @ elem_coords    
                J_inv = np.linalg.inv(J)
                J_q = np.linalg.det(J)

                # Check if the Jacobian is negative
                if J_q < 0:
                    print(f'Negative Jacobian Detected in element {elem_label}')

                # Update elemental mass and stiffness matrices
                elem_mass += rho_c * np.outer(N, N) * J_q * w_q  

                B = J_inv @ N_deriv.T
                elem_stiff += (B.T @ kappa_ij @ B) * J_q * w_q
                
        # Assembly  
        # Update the global mass and stiffness matrices 
        for i in range(len(elem_nodes)):
            for j in range(len(elem_nodes)):
                mass_mat[elem_nodes[i]-1, elem_nodes[j]-1] += elem_mass[i, j]
                stiffness_mat[elem_nodes[i]-1, elem_nodes[j]-1] += elem_stiff[i, j]
                
            # Update the global forcing vector
            F_vect[elem_nodes[i]-1] += elemF_vect[i]

    # Apply initial conditions
    if elem_type.lower() == 'quadrilateral':
        left_idx = [node[0] -1 for node in subdomain_left]
        d_vect[left_idx] = 300

        for node_id, node in subdomain_right:
            d_vect[node_id-1] = 300 + 20 * (node[0] - 0.5)

    elif elem_type.lower() == 'triangle':
        left_idx = [node[0] -1 for node in subdomain_left]
        d_vect[left_idx] = 300

        for node_id, node in subdomain_right:
            d_vect[node_id-1] = 300 + 10 * (node[0] - 0.5)

    # Time steps asked to be recorded in the assignment
    plot_steps = [10, 25, 100]
    snapshots = {}

    # Check for stability condition
    if alpha < 0.5:

        # Get the maximum of generalized eigen values
        lam_max = eigh(stiffness_mat, mass_mat, eigvals_only=True)[-1]

        # Get the optimum time step to ensure stability 
        dt_opt = 2/((1 - 2 * alpha) * lam_max)

        # Modify the time step to ensure stability
        if dt > dt_opt:
            print(f"Given time step {dt}")
            print(f"Optimum time step {dt_opt}")
            dt = 0.99 * dt_opt  # The time step is kept a bit smaller than the optimum value 
            print(f"Modified time step {dt}")

    # Time integration loop 
    for step in range(1, max(plot_steps) + 1):

        # Create the combined stiffness matrix and forcing vector following the 'd' method 
        combined_stiffness = mass_mat + alpha * dt * stiffness_mat
        combined_forcing = (mass_mat - (1 - alpha) * dt * stiffness_mat) @ d_vect + dt * F_vect

        # Apply Dirichlet BC
        combined_stiffness_D, combined_forcing_D, d_vect, idx_list = dirichlet_Bc(
                                                                            nodes, 
                                                                            combined_stiffness, 
                                                                            combined_forcing, 
                                                                            d_vect, 
                                                                            dirichlet_list
                                                                            )
        # Solve the reduced 'Ax = b' equation after applying Dirichlet_BC 
        d_temp = np.linalg.solve(combined_stiffness_D, combined_forcing_D)

        # Find the indices of nodes where Dirichlet_BC is not applied
        free_idx = [i for i in range(len(nodes)) if i not in idx_list]

        # Assign the calculated values to the nodes without dirichlet_BC
        d_vect[free_idx] = d_temp

        # Save snapshots of the result at the required time steps
        if step in plot_steps:
            snapshots[step] = d_vect.copy().flatten()

    return nodes, elements, d_vect, snapshots, dt, nel

def post_process(
        nodes, 
        elements, 
        snapshots, 
        dt, 
        scheme_name, 
        elem_type,
        nel
        ):

    # Get nodal coordinates
    x_coords = np.array([node[1][0] for node in nodes])
    y_coords = np.array([node[1][1] for node in nodes])

    # Create polygons for the mesh  
    polys = [[nodes[n - 1][1] for n in elem[1]] for elem in elements]

    # Colorbar limits
    vmin = 300.0
    vmax = 310.0 if elem_type.lower() == 'quadrilateral' else 305.0
    levels = np.linspace(vmin, vmax, 50)
    axis_ticks = np.linspace(0, 1, 11)
    cbar_ticks = np.linspace(vmin, vmax, 6)

    for step, T in snapshots.items():
        fig, ax = plt.subplots(figsize=(8, 6.5))

        # Create temperature contour plot
        contour = ax.tricontourf(
            x_coords, y_coords, T, levels=levels, cmap='jet',
            vmin=vmin, vmax=vmax, extend='both'
        )

        # Plot the mesh
        mesh = PolyCollection(
            polys, facecolors='none', edgecolors='black',
            linewidths=0.35, alpha=0.5
        )
        ax.add_collection(mesh)

        # Labels, colorbar, and dt
        cbar = fig.colorbar(contour, ax=ax, ticks=cbar_ticks)
        cbar.set_label('Temperature, $u$ (K)')
        ax.set_title(
            f"{scheme_name} ({elem_type.capitalize()}, nel = {nel})\n"
            f"Step = {step}, $\\Delta t$ = {dt:.4g} s, t = {step * dt:.4g} s"
        )
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_aspect('equal')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(axis_ticks)
        ax.set_yticks(axis_ticks)

        plt.tight_layout()
        plt.savefig(f"{elem_type.capitalize()}_{scheme_name}_step{step}.png", dpi=200)
        plt.close(fig)
        #plt.show()


elem_types = ['quadrilateral', 'triangle']
schemes = {
    "Backward Euler": 1.0,
    "Forward Euler" : 0.0,
    "Mid-Point": 0.5
}

dirichlet_list = []
for elem_type in elem_types:
    for scheme, alpha in schemes.items():
        if elem_type.lower() == 'quadrilateral':
            g1 = 300
            g2 = 310
            dirichlet_list = [[0.0, g1], [w, g2]]

        elif elem_type.lower() == 'triangle':
            g1 = 300
            g2 = 305

            dirichlet_list = [[0.0, g1], [w, g2]]

        print(f"Solving with '{elem_type.capitalize()}' elements and '{scheme}' time integration scheme...")
        nodes, elements, d_vect, snapshots, dt_plot, nel = solver(
                                            w,
                                            h,
                                            nen_x,
                                            nen_y,
                                            dirichlet_list,
                                            elem_type,
                                            alpha,
                                            dt,
                                            f=None,
                                            neumann_list=None      
                                            )

        # Call post processing function to plot the results
        post_process(nodes, elements, snapshots, dt_plot, scheme, elem_type, nel)
        print('Saved the figures for the required time steps.')
        print()

print('Done with everything.')