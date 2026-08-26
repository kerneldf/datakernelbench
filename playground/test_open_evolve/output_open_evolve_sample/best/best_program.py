def bubble_sort(array):
    n = len(array)

    while n > 1:
        new_n = 0
        swapped = False
        for i in range(1, n):
            if array[i - 1] > array[i]:
                array[i - 1], array[i] = array[i], array[i - 1]
                new_n = i
                swapped = True
        if not swapped:
            break
        n = new_n

    return array

def solve(data):
    # EVOLVE-BLOCK-START
    return bubble_sort(data)
    # EVOLVE-BLOCK-END