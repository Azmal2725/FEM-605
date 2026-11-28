import numpy as np
import matplotlib.pyplot as plt

mesh_criteria = [(3, 'linear'), (100, 'linear'), (3, 'quadratic'), (100, 'quadratic')]

# Given constants
E = 1e11 # Pa
A = 1e-4 # m^2
f_curlyBar = 1e6 # Nm^-1
f_bar = 1e7 # Nm^-2
L = 0.1 #m

# Dirichlet Bc
g1 = 0 
g2 = 0.001 # m 

# Neumann Bc
h = 1e6 # N

# Choosing 2 point Gauss Quadrature
q = 2
xi_list = [-1/np.sqrt(3), 1/np.sqrt(3)]
w_q = 1

# Function to mesh the domain
def create_mesh(
        L, 
        nel, 
        elem_type
        ):
    
    # Get element size
    elem_size = L/nel

    # Create nodes based on the type of shape function i.e element type 
    if elem_type == 'linear':
        
        nodal_coords = np.arange(0, L+elem_size/2, elem_size)

    elif elem_type == 'quadratic':

        nodal_coords = np.arange(0, L+elem_size/4, elem_size/2)

    # Get node labels
    node_labels = np.arange(1, len(nodal_coords)+1)

    # Create a list containing node labels and nodal coordinates of each node
    nodes = [[int(label), float(round(coord, 6))] for label, coord in zip(node_labels, nodal_coords)]

    # Get nodes per element
    lb = 0
    ub = elem_size
    connectivity = []
    while True:
        temp_con = []
        for node in nodes:
            if node[1]>=round(lb, 6) and node[1]<=round(ub, 6):
                temp_con.append(node[0])
        connectivity.append(temp_con)
        temp_con = []

        if ub >= L:
            break

        lb += elem_size
        ub += elem_size

    # Get element labels
    element_labels = np.arange(1, nel+1)    

    # Create a list containing element labels and node labels per element
    elements = [[int(label), con] for label, con in zip(element_labels, connectivity)] 

    return nodes, elements, elem_size

# Function to calculate shape functions
def shape_function(
        order, 
        xi
        ):

    # Calculate shape functions and their derivatives for linear elements
    if order == 'linear':
        N1 = (1-xi)/2
        N2 = (1+xi)/2
        N1_x = -1/2
        N2_x = 1/2
        return [N1, N2],  [N1_x, N2_x]

    # Calculate shape functions and their derivatives for quadratic elements
    elif order == 'quadratic':
        N1 = -(1-xi)*xi/2
        N2 = (1-xi)*(1+xi)
        N3 = (1+xi)*xi/2
        N1_x = (-1 + 2*xi)/2
        N2_x = -2*xi
        N3_x = (1+2*xi)/2
        return [N1, N2, N3], [N1_x, N2_x, N3_x]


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
        
        for node in nodes:
            if round(node[1], 6) == round(dir_bc[0], 6):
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

# Function to interpolate x at quadrature points
def xi_to_x(N, elem_coords):
    if len(N)<3:
        x = elem_coords[0] * N[0] + elem_coords[1] * N[1]
    else:
        x = elem_coords[0] * N[0] + elem_coords[1] * N[1] + elem_coords[2] * N[2]

    return x

# Solver function
def solver(
        L, 
        dirichlet_list,  
        f, 
        nel, 
        elem_type, 
        f_over_x=None,
        neumann_list = None
        ):
    if elem_type == "linear" or elem_type == "quadratic":

        # Meshing
        nodes, elements, elem_size = create_mesh(
                                        L, 
                                        nel, 
                                        elem_type
                                        )

        # Get nodal coordinates
        coords = []
        for node in nodes:
            coords.append(node[1])

        # Pre allocate global stiffnes matrix, global forcing vector, global solution vector
        stiffness_mat = np.zeros((len(nodes), len(nodes)))
        F_vect = np.zeros((len(nodes), 1))
        d_vect = np.zeros((len(nodes), 1))

        # Loop through each element 
        for element in elements:

            # Define the Jacobian for this problem
            J = elem_size/2

            # Get the label and nodes for this element
            elem_label = element[0]
            elem_nodes = element[1]
            elem_coords = [nodes[elem_node - 1][1] for elem_node in elem_nodes]

            # Pre allocate local stiffness matrix and local forcing vector for each element
            elem_mat = np.zeros((len(elem_nodes), len(elem_nodes)))
            elemF_vect = np.zeros((len(elem_nodes), 1))

            # Loop through quadrature points
            for xi in xi_list:

                # Get shape functions and derivatives of shape functions for each quadrature point
                N , N_x = shape_function(
                                elem_type, 
                                xi
                                )

                # Calculate x and f for the 4th case 
                if f_over_x is not None:
                    x = xi_to_x(
                        N, 
                        elem_coords
                        )
                    f = f_over_x * x

                # Quadrature
                # Populate the local stiffness matrix and local forcing vector
                for i in range(len(elem_nodes)):
                    for j in range(len(elem_nodes)):

                        # Update the local stiffness matrix
                        elem_mat[i, j] += E * A * N_x[i] * N_x[j] * 1/J * w_q

                    # Update the local forcing vector
                    elemF_vect[i] += N[i] * f * J * w_q

            # Assembly  
            # Update the global stiffness or K matrix 
            for i in range(len(elem_nodes)):
                for j in range(len(elem_nodes)):
                    stiffness_mat[elem_nodes[i]-1, elem_nodes[j]-1] += elem_mat[i, j]
                    
                # Update the global forcing vector
                F_vect[elem_nodes[i]-1] += elemF_vect[i]

        # Apply Neumann BC
        if neumann_list is not None:
            for nemann in neumann_list:
                location = np.where(np.array(coords) == nemann[0])
                F_vect[location] += nemann[1] 

        # Apply Dirichlet BC
        stiffness_mat_D, F_vect_D, d_vect, idx_list = dirichlet_Bc(
                                                            nodes, 
                                                            stiffness_mat, 
                                                            F_vect, 
                                                            d_vect, 
                                                            dirichlet_list
                                                            )
        # Determine solution vector with Dirichlet BC
        d_vect_D = np.linalg.inv(stiffness_mat_D)@F_vect_D

        # Determine the global solution vector 
        d_vect_indices = np.arange(len(d_vect))
        indices = np.where(~np.isin(d_vect_indices, idx_list))[0]
        for i, index in enumerate(indices):
            d_vect[index] = d_vect_D[i]

        return coords, d_vect
    
    else:
        print("Wrong element type has been assigned.")
        print("Element type should be either 'linear' or 'quadratic'.")

# Function to plot the results
def post_process(
        problem_num, 
        x, 
        u_exact, 
        coords, 
        u_fem
        ):
    
    fig, ax = plt.subplots()
    ax.plot(x, u_exact, color = 'blue', label = 'Exact')
    ax.scatter(coords, u_fem, color = 'red', s = 10, label = 'FEM')
    ax.set_xlabel('Nodal Location (m)')
    ax.set_ylabel('Nodal Displacement (m)')
    ax.set_title(f'{problem_num}_{elem_type}_{nel}')
    ax.legend()
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, color='gray', alpha=0.7)
    fig.savefig(f'{problem_num}_{elem_type}_{nel}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# Solve the given problems

'Problem (i)'
problem_num = '(i)'
dirichlet_list = [[0.0, g1], [L, g2]]
f = 0

# Determine the exact solution
x = np.linspace(0, L, 200)
u_exact = (-f / (2 * E * A)) * x**2 + ((g2 - g1) / L + (f * L) / (2 * E * A)) * x + g1

# Solve with FEM 
for criterion in mesh_criteria:
    nel = criterion[0]
    elem_type = criterion[1]

    coords, u_fem = solver(
        L = L,
        dirichlet_list = dirichlet_list,  
        f = f, 
        nel = nel, 
        elem_type = elem_type
        )
    
    # Plot the results
    post_process(
            problem_num,
            x,
            u_exact,
            coords,
            u_fem
        )   
print(f'Saved all the figure for problem {problem_num}.')


'Problem (ii)'
problem_num = '(ii)'
dirichlet_list = [[0.0, g1], [L, g2]]
f = f_curlyBar

# Determine the exact solution
x = np.linspace(0, L, 200)
u_exact = (-f / (2 * E * A)) * x**2 + ((g2 - g1) / L + (f * L) / (2 * E * A)) * x + g1

# Solve with FEM 
for criterion in mesh_criteria:
    nel = criterion[0]
    elem_type = criterion[1]

    coords, u_fem = solver(
        L = L,
        dirichlet_list = dirichlet_list, 
        f = f, 
        nel = nel, 
        elem_type = elem_type,
        )
    
    # Plot the results
    post_process(
        problem_num,
        x,
        u_exact,
        coords,
        u_fem
    )   
print(f'Saved all the figures for problem {problem_num}.')


'Problem (iii)'
problem_num = '(iii)'
dirichlet_list = [[0.0, g1]]
f = f_curlyBar
neumann_list = [[L, h]]

# Determine the exact solution
x = np.linspace(0, L, 200)
u_exact = (-f / (2 * E * A)) * x**2 + ((f * L + h) / (E * A)) * x + g1

# Solve with FEM 
for criterion in mesh_criteria:
    nel = criterion[0]
    elem_type = criterion[1]

    coords, u_fem = solver(
        L = L,
        dirichlet_list = dirichlet_list, 
        f = f, 
        nel = nel, 
        elem_type = elem_type,
        neumann_list=neumann_list
        )
    
    # Plot the results
    post_process(
        problem_num,
        x,
        u_exact,
        coords,
        u_fem
    )   
print(f'Saved all the figures for problem {problem_num}.')


'Problem (iv)'
problem_num = '(iv)'
dirichlet_list = [[0.0, g1], [L, g2]]
f_over_x = f_bar

# Determine the exact solution
x = np.linspace(0, L, 200)
u_exact = (-f_over_x / (6 * E * A)) * x**3 + ((g2 - g1) / L + (f_over_x * L**2) / (6 * E * A)) * x + g1

# Solve with FEM 
for criterion in mesh_criteria:
    nel = criterion[0]
    elem_type = criterion[1]

    coords, u_fem = solver(
        L = L,
        dirichlet_list = dirichlet_list, 
        f = 0,   
        nel = nel, 
        elem_type = elem_type,
        f_over_x=f_over_x
        )
    
    # Plot the results
    post_process(
        problem_num,
        x,
        u_exact,
        coords,
        u_fem
    )   
print(f'Saved all the figures for problem {problem_num}.')